# Cold paths and `Wide` helpers for real zeta derivatives

This file proves `zeta_deriv_cold.rs`, which evaluates finite real
$\zeta^{(n)}(x)$ ($x \ne 1$, $1 \le n \le 2^{63} - 1$) outside the fast path
of `zeta_deriv.rs` and provides shared `Wide` building blocks. All thresholds,
constants, and truncation remainders are certified in interval arithmetic by
`zeta_deriv.py` ($u = 2^{-53}$).

Negative half-line cold paths ($x < -1$) are proved in
`zeta_deriv_neg_cold.md`.

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ZetaDeriv::complete` (pole disk) | $n \ge 20$, $\vert x - 1\vert \le R_{\text{pole}}(n)$ | $\le 0.5 + 2^{-4}$ ULP (or exact signed overflow for $n \ge 600$) |
| `ZetaDeriv::complete` (`Wide` Stieltjes) | $1 \le n \le 26$, $\vert x - 1\vert \le 2$ | $\le 0.5 + 2^{-4}$ ULP (including $\vert x - 1\vert < 2^{-19}$) |
| `ZetaDeriv::complete` (positive tail) | $x > 3$, $1 \le n \le 2^{63} - 1$ | $\le 0.5 + 2^{-4}$ ULP, including subnormals, exact overflow, and signed zero |
| `ZetaDeriv::complete` (negative half-line) | $x < -1$ outside $R_{\text{pole}}(n)$ | delegated to `ZetaDeriv::neg_cold` (`zeta_deriv_neg_cold.md`) |

## Pole-dominance bound and `Wide` Stieltjes

Writing $h(z) = \zeta(z) - 1/(z - 1)$ (DLMF 25.2.4), Cauchy's inequality on
$|w - 1| = \tilde R$ bounds every Stieltjes coefficient by
$|c_{k}| \le M(\tilde R)\tilde R^{-k}$, yielding for every $r = |z - 1| < \tilde R$

$$
\frac{|h^{(n)}(z)|}{n!/r^{n + 1}}
\le M(\tilde R)\thinspace\tilde R\Bigl(\frac{r}{\tilde R - r}\Bigr)^{n + 1}.
$$

For $\tilde R \ge 20$ the bound
$M(\tilde R) \le 8(\tilde R + 2)\exp(\tilde R\thinspace\operatorname{hypot}(L, \pi/2))$
with $L = \max(0, \ln(\tilde R/(2\pi)))$ follows directly. Write
$w = \sigma + it$ with $|w - 1| = \tilde R$ and $a = 1 - \sigma$, so
$a^{2} + t^{2} = \tilde R^{2}$.

If $\sigma \le 0$ then $a \ge 1$ and
$|\Gamma(a - it)| \le \Gamma(a)$ by the integral triangle inequality, while
$\ln\Gamma(a) \le a\ln a$ from $\psi(a) < \ln a$ integrated from $1$; with
$\chi(w) = 2^{w}\pi^{w - 1}\sin(\pi w/2)\Gamma(1 - w)$ (DLMF 25.4.2) and
$|\sin(\pi w/2)| \le e^{\pi|t|/2}$ this gives

$$
\ln|\chi(w)| \le a\ln\frac{a}{2\pi} + \frac{\pi|t|}{2} + \ln 2
\le \tilde R\operatorname{hypot}(L, \pi/2) + \ln 2
$$

by Cauchy–Schwarz over $(a, |t|)$.

For $\operatorname{Re}u > 0$ with
$|u - 1| \ge 20$, Euler–Maclaurin (DLMF 25.2.9) with cutoff
$N = \lfloor|u - 1|\rfloor + 2$ and four Bernoulli terms bounds
$|\zeta(u)| \le 2|u - 1| + 2$.

The prefix contributes at most $N - 1$, the
integral term at most $1.2$, the Bernoulli terms at most $0.1$, and the
remainder at most $0.002|u - 1|$.

Combining, for $\sigma \le 0$,
$|h(w)| \le |\chi(w)|\cdot|\zeta(1 - w)| + 1/\tilde R \le 8(\tilde R + 2)\exp(\tilde R\operatorname{hypot}(L, \pi/2))$,
and for $\sigma > 0$,
$|h(w)| \le |\zeta(w)| + 1/\tilde R \le 2\tilde R + 3$, which is smaller.

`zeta_deriv.py` certifies $|h^{(n)}(z)| < 2^{-68}\cdot n!/r^{n + 1}$ for
$r \le 1$ ($n \ge 20$), $r \le 2$ ($n \ge 27$), and $r \le 0.20 n/\ln n$ across
all $50 \le n \le 2^{63} - 1$ (evaluated as `0.199 * n / ln(n)` in binary64 so
rounding stays strictly inside $0.20 n/\ln n$).

For $n \ge 600$ put $P(n) = n!/r_{n}^{n + 1}$ at the largest disk radius
$r_{n} = 0.20n/\ln n$; then

$$
\frac{P(n + 1)}{P(n)} = \frac{n + 1}{r_{n + 1}}
\left(\frac{r_{n}}{r_{n + 1}}\right)^{n + 1}
> 5\ln(n + 1)e^{-2} > 1 \qquad (n \ge 600),
$$

since $r_{n}/r_{n + 1} > n/(n + 1)$ and
$(n/(n + 1))^{n + 1} \ge e^{-(n + 1)/n} \ge e^{-2}$ from $\ln(1 + t) \le t$.
As `zeta_deriv.py` certifies $\log_{2}P(600) \ge 2135.7$, every real operand
in the pole disk with $n \ge 600$ overflows to $-\infty$ ($x < 1$) or
$(-1)^{n}\infty$ ($x > 1$).

For $1 \le n \le 26$ and $|x - 1| \le 2$ (when $|x - 1| < 2^{-19}$ or
$|x - 1|^{-(n + 1)}$ exceeds double-word exponent range), `stieltjes_wide`
evaluates the Stieltjes series in `Wide` arithmetic.

The hard tail beyond $k = 51$ is $< 2^{-96.2}$ of the pole term and the
post-break tail
(break at term exponent $90$ below the pole, $j \ge 6$) is at most
$0.79\cdot 2^{-89}$ of the pole (`zeta_deriv.py`).

So the total truncation is $\le 2^{-88}$ of the pole term with no cancellation, leaving $> 87$
accurate bits before rounding.

## Positive tail ($x > 3$)

Every term of $(-1)^{n}\zeta^{(n)}(x) = \sum_{k = 2}^{\infty}(\ln k)^{n}k^{-x}$
is strictly positive, eliminating subtractive cancellation. Writing
$f(t) = (\ln t)^{n}t^{-x}$ (unimodal with peak $M = (n/(ex))^{n}$ at
$t_{\ast} = e^{n/x}$) and $I = \int_{1}^{\infty} f(t)\thinspace dt = n!/(x - 1)^{n + 1}$,
the unimodal integral test gives

$$
I - M \le |\zeta^{(n)}(x)| \le I + M, \qquad
|\zeta^{(n)}(x)| \ge (\ln k)^{n}k^{-x}\quad (k \ge 2).
$$

### High orders ($n \ge 50000$)

The ratio $r_{k} = (\ln\ln k)/(\ln k)$ attains its unique maximum over
integers $k \ge 2$ at $k = 15$ ($r_{15} \approx 0.3678768$), strictly separated
from $k = 16$ and $k = 14$. `zeta_deriv.py` certifies that inside the
representable band $|n\ln\ln 15 - x\ln 15| \le 760$:

- for $n \ge 500000$, all terms $k \ne 15$ sum to less than $2^{-110.6}T_{15}$;
- for $50000 \le n < 500000$, all terms outside $\lbrace 13, \dots, 18\rbrace$
  sum to less than $2^{-140.3}T_{15}$.

Each exponent $n\ln\ln k - x\ln k$ is formed in 256-bit `Quad` arithmetic from
the certified 4-word (212-bit) tables `ZETA_DERIV_PEAK_LNLN` and
`ZETA_DERIV_PEAK_LN` (table error $< 2^{-205}$, giving $< 2^{-142}$ after
multiplication by $n < 2^{63}$), then exponentiated via 104-bit `exp_wide`
and rounded once.

`exp_wide` reduces modulo $\ln 2$, scales by $2^{-4}$, sums 13 `Wide` Taylor
terms with remainder $< 2^{-113.8}$, and squares four times.

Similarly, `ln_dw_pair` forms the 104-bit `ComplexZetaCold::ln_dw`
(`complex_zeta_rs.md`) and adds the first-order correction $v_{l}/v_{h}$
(omitting at most $(v_{l}/v_{h})^{2}/2 \le 2^{-107}$) for all positive normal
binary64 pairs up to $\Omega_{64}$.

Outside the representable band, $x > 0.3679n + 300$ with $n \ge 50000$ gives
exact signed zero (`zeta_deriv.py`): writing $r_{k} = (\ln\ln k)/(\ln k) \le 1/e$
(the maximum of $\ln u/u$ at $u = e$), every exponent satisfies
$n\ln\ln k - x\ln k < -\ln k\thinspace(n(0.3679 - r_{k}) + 300)$, whose bracket
grows with $n$, so $n = 50000$ is the worst case.

At $n = 50000$ the terms $2 \le k \le 63$ sum to at most $2^{-1175.9}$ in ball
arithmetic, and for $k \ge 64$ the bracket exceeds $1560$ (since
$r_{k} \le r_{64}$ as $\ln u/u$ decreases for $u > e$), bounding the tail by
$64^{-1560}(1 + 64/1559)$.

The total is $< 2^{-1075}$, below half the least
subnormal, hence exact signed zero. The same gate and bound are used by the
complex peak evaluator in `complex_zeta_deriv_cold.md`.

### Intermediate and moderate orders ($1 \le n < 50000$)

For every real $t \ge 2$, $\ln\ln t \le (\ln t)/e$ (the maximum of
$\ln u/u$ at $u = e$ is $1/e < 0.3679$).

Hence $x > 0.3679n + 1100$ gives
$n\ln\ln k - x\ln k < -1100\ln k$ for every integer $k \ge 2$, so
$T_{k} \le k^{-1100}$ and
$\sum_{k \ge 2}T_{k} \le 2^{-1100} + \int_{2}^{\infty}t^{-1100}\thinspace dt$
$= 2^{-1100}(1 + 2/1099) < 2^{-1075}$: exact signed zero.

- For $1500 \le n < 50000$ ($n/x \le 8$) or $x \ge 180$ ($n/x \le 5.8$),
  $t_{\ast} = e^{n/x} \le e^{8} < 2982$; summing the active `Wide` Dirichlet
  window around $k_{\ast} = \max(2, \operatorname{round}(t_{\ast}))$ until
  $\ln T_{k} < \ln T_{k_{\ast}} - 62$ omits less than $2^{-84}|\zeta^{(n)}(x)|$
  and retains exact subnormals down to $2^{-1074}$. Above the $n/x$ threshold,
  the peak term exceeds $e^{715} > \Omega$ (exact overflow).
- For $3 < x < 180$ and $1 \le n < 1500$ outside the Dirichlet window,
  differentiated Euler–Maclaurin (DLMF 25.2.9) in `Wide` with
  $(N, M) = (32, 16)$ on $(3, 64)$ and $(N, M) = (64, 20)$ on $[64, 180)$ keeps
  every truncation and rounding error below $2^{-64}|\zeta^{(n)}(x)|$.
