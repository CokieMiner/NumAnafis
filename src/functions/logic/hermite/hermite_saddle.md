# Negative-degree Hermite saddle-point quadrature

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `HermiteSaddle::eval` | $p \ge 16$, finite nonzero $x$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `HermiteSaddle::shifted_pair` | $0 < p < 16$, $x \in (0, 12)$ | relative error $< 2^{-66}$ in `Wide` |

`hermite_saddle.rs` evaluates $H_{-p}(x)$ ($p > 0$) through its strictly
positive Laplace integral representation, avoiding all cancellation across
both signs of $x$.

## Saddle-point representation

For $p > 0$ and all real $x$,
$$
H_{-p}(x) = \frac{1}{\Gamma(p)} \int_{0}^{\infty} e^{-s^{2} - 2xs} s^{p - 1}\thinspace ds.
$$
The unique positive stationary point of $-s^{2} - 2xs + p\ln s$ is
$$
t_{0} = \frac{-x + \sqrt{x^{2} + 2p}}{2} = \frac{p}{x + \sqrt{x^{2} + 2p}} > 0,
$$
evaluated by the first form for $x < 0$ and the second for $x \ge 0$ in
double words via `Multiplier::double_sqrt` (relative error $\le 5.2u^{2}$,
zero cancellation). Setting $N = 2t_{0}^{2} + p \ge p$, $\sigma = N^{-1/2}$,
and $s = t_{0} e^{\sigma u}$ uses the stationary identity
$-t_{0}^{2} - 2xt_{0} = t_{0}^{2} - p$ to yield
$$
H_{-p}(x) = \frac{t_{0}^{p} e^{t_{0}^{2} - p} \sigma}{\Gamma(p)} \int_{-\infty}^{\infty} e^{\psi(u)}\thinspace du,
$$
where
$$
\psi(u) = -t_{0}^{2}(e^{\sigma u} - 1)^{2} - p(e^{\sigma u} - 1 - \sigma u) \le 0.
$$
Both terms of $\psi(u)$ are nonpositive for every real $u$, so the integrand
lies in $(0, 1]$ with zero cancellation.

## Cancellation-free log prefactor

Expanding $\ln\Gamma(p) = (p - \frac{1}{2})\ln p - p + \ln\sqrt{2\pi} + \mu(p)$
via `Gamma::correction` cancels the $-p$ terms identically:
$$
\ln\text{pre} = t_{0}^{2} + p\ln\frac{t_{0}}{p} + \frac{1}{2}\ln\frac{p}{N} - \ln\sqrt{2\pi} - \mu(p).
$$
On the fast domain $|x| < 2^{200}$ and $16 \le p < 2^{24}$, $t_{0}^{2}$ stays
below $2^{27}$ on the finite frontier, so double-word cancellation between
$t_{0}^{2}$ and $p\ln(t_{0}/p)$ is at most 27 bits, leaving at least 75 bits
of precision before exponentiation. Beyond $|x| \ge 2^{200}$ or $p \ge 2^{24}$,
`HermiteCold::neg_saddle_huge` (`hermite_cold.md`) resolves cancellation in
`FixedPower`. Early checks $\ln\text{pre} > 715$ and $\ln\text{pre} < -755$
decide strict overflow and underflow in $O(1)$ before summing.

## Discretization and truncation error

Let $\alpha = 2t_{0}^{2}/N \in [0, 1]$, so $N = p / (1 - \alpha)$ and
$\theta = b/\sqrt{N} = b\sqrt{(1 - \alpha)/p}$. For any horizontal line
$u = r \pm ib$ with $2\theta < \pi/2$, maximizing each component of
$\operatorname{Re}\psi(r + i\theta)$ over $r \in \mathbb{R}$ gives
$$
\operatorname{Re}\psi(r + i\theta) \le \frac{\alpha b^{2}}{2\cos(2\theta)} - p\ln(\cos\theta),
$$
which is decreasing in $p$. At $p_{\min} = 16$, $h = 5/16$, and $b = 2.9$,
`hermite.py` certifies over 1024 subintervals of $\alpha \in [0, 1]$ that the
Trefethen–Weideman trapezoidal discretization error is strictly below
$2^{-68.3}$. Truncating each tail once $\psi(kh) < -56$ drops less than
$4e^{-56} < 2^{-78}$ (`hermite.py`).

For $|s| \le 2^{-8}$, `expm1_sub_dw` evaluates
$(e^{s} - 1 - s)/s^{2} = \frac{1}{2} + s P(s)$ using the certified polynomial
`HERMITE_EXPM1_SUB` (`hermite.py`), avoiding cancellation near $s = 0$.
Summing the positive exponential weights with `two_sum` compensation keeps the
quadrature relative error below $2^{-67}$. Combining $\ln\text{pre}$ and
$\ln(\text{sum})$ in double words and applying `Power::exponential_sum` on the
normal range $|s| < 700$ (or `Power::wide_exp` on $|s| \ge 700$, rounding
once through `Wide::round` without subnormal double rounding) yields at most
$0.5 + 2^{-7}$ ULP.

## Shifted pair for $0 < p < 16$ and $x \in (0, 12)$

Setting $q = p + 16 \in (16, 32)$, `saddle_pair_wide` computes
$$
H_{-q}(x) = \text{pre}\cdot J_{0}, \qquad
H_{-q - 1}(x) = \text{pre}\cdot \frac{t_{0}}{q} J_{1}, \qquad
J_{1} = h\sum_{k} e^{\psi(kh) + \sigma kh}
$$
in one shared loop (same $t_{0}$ and exponential weights), then runs 16
all-positive upward steps
$$
H_{-k + 1}(x) = 2x H_{-k}(x) + 2k H_{-k - 1}(x)
$$
in `Wide`. Because every term is strictly positive, no cancellation occurs and
the relative error remains below $2^{-66}$.
