# Shared double-word Legendre helpers

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `sum_norm`, `diff_norm` | finite double words | normalized double-word sum/difference ($\le 3u^{2}$) |
| `sin_cos_pi_dw` | finite normalized double word | $(\sin(\pi z), \cos(\pi z))$ to $< 2^{-96}$ |
| `ln_one_plus_over_minus` | $\vert x\vert < 1$ | $\ln((1 + x)/(1 - x))$ to $< 2^{-100}$ |
| `log_gamma_ratio` | $z_{2}, z_{2} + \delta \ge 16$ | $\ln(\Gamma(z_{2} + \delta)/\Gamma(z_{2}))$ to $< 2^{-95}$ |
| `ln_rgamma_dw` | $\vert z\vert < 10^{9}$ | $(\ln\vert 1/\Gamma(z)\vert, \operatorname{sgn})$ to $< 2^{-66}$ |
| `wide_pow` | `Wide` base, `u32` exponent | relative error $\le 3 p u^{2}$ |
| `eval_zero` | finite $\nu' \ge -1/2$, finite $\mu$ | $P_{\nu}^{\mu}(0)$ to $\le 0.5 + 2^{-7}$ ULP |

`legendre_math.rs` collects the shared double-word and `Wide` helpers used by
`legendre.rs` and `legendre_continuous.rs`.

## Half-turn reduction for arbitrary double words (`sin_cos_pi_dw`)

Any component with $|w| \ge 2^{53}$ is an even integer and contributes $0$
modulo $2$, while $1 \le |w| < 2^{53}$ reduces exactly into $[-1, 1]$ via
$w - 2\operatorname{round}(w/2)$. For $|r_{h}| < 2^{-480}$, scaling by
$2^{200}$ before multiplying by $\pi$ keeps subnormal arguments exact while
$(\sin(\pi r), \cos(\pi r)) = (\pi r, 1)$ to $> 950$ bits. Otherwise the
normalized reduced sum $r_{h} + r_{l}$ satisfies
$|r_{l}| \le u|r_{h}| \le 2^{-53}$, passes $r_{h}$ to `Angle::half_turns`
with `sine_cosine_double`, and applies the first-order double-word angle shift
$\pi r_{l}$ (with $|\pi r_{l}| < 2^{-51}$, dropping
$(\pi r_{l})^{2}/2 < 2^{-103}$).

## Cancellation-free ratio logarithm (`ln_one_plus_over_minus`)

For $|x| < 2^{-6}$, $\ln((1 + x)/(1 - x)) = 2\operatorname{atanh}(x)$ is
summed as $2x\sum_{k = 0}^{8} x^{2k}/(2k + 1)$ in double words (tail
$< 2 \cdot 2^{-114}/19 < 2^{-117}$). For $|x| \ge 2^{-6}$, `1.0.two_sum(x)`
and `1.0.two_sum(-x)` are exact and `Reduction::extended_sum` evaluates both
logarithms to $> 102$ bits without cancellation.

## Cancellation-free Stirling ratio (`log_gamma_ratio`)

For $z_{2} \ge 16$, $z_{1} = z_{2} + \delta \ge 16$, and
$|\delta| < z_{2}/4$, writing $u = \delta/z_{2}$ gives
$$
\ln\frac{\Gamma(z_{2} + \delta)}{\Gamma(z_{2})} = \delta\ln z_{2} + z_{2}\bigl(\ln(1 + u) - u\bigr) + \left(\delta - \frac{1}{2}\right)\ln(1 + u) + \mu(z_{1}) - \mu(z_{2}),
$$
with $\ln(1 + u)$ and $\ln(1 + u) - u$ summed by 18-term alternating series in
double words on $|u| < 2^{-6}$ (tail $< 2^{-118}$). For $z_{2} \ge 2^{110}$
and finite exponents ($|\delta| \le 20$), the remaining terms are bounded by
$2^{-101}$, so $\delta\ln z_{2}$ alone avoids overflow of $z_{2}^{2}$ and
subnormal underflow of $1/z_{2}$ up to $z_{2} \le 2^{1023}$.

## Exact origin evaluator (`eval_zero`)

For $\mu \le -180$, $P_{\nu}^{\mu}(0)$ strictly underflows to $0$. For
general finite $(\nu', \mu)$, reducing $\nu'$ and $\mu$ exactly modulo $4$
splits $2a = \nu' - \mu + 2$ and $2b = 1 - \nu' - \mu$ into quarter-turns
$q \in \lbrace 0, 1, 2, 3\rbrace$ and exact fractional double words
$2f \in [-1, 1]$, giving $\sin(\pi a)$ and $\sin(\pi b)$ as shifted double
words down to $f = 2^{-1075}$ without losing low words at $|\nu'| \ge 2^{106}$.
In the large-$\nu'$ strip $a \ge 16, b \le -15$, Euler reflection cancels the
large factorials via `log_gamma_ratio(a, mu - 0.5)`. When $a \ge 10^{6}$ and
$|\delta| > 1000$ ($\delta = \mu - 1/2$), $|\delta|\ln a > 13815$ dominates
even the smallest nonzero binary64 sine factor ($\ln|\sin(\pi b)| > -744$),
strictly certifying signed overflow ($\delta > 1000$) or underflow
($\delta < -1000$). Outside that strip, $a \ge b$ and $\mu > -180$ imply that
$|a| \ge 10^{9}$ or $|b| \ge 10^{9}$ occurs only for $b \le -10^{9}$ and
$a < 16$, where $\mu = 3/2 - a - b > 10^{9} - 15$ and
$\ln\Gamma(1 - b) > 2 \cdot 10^{10}$ strictly certify signed overflow with
the sign of $1/(\Gamma(a)\Gamma(b))$ (zero when either sine vanishes). For
positive subnormal $0 < 2z < 2^{-1021}$,
$\ln(1/\Gamma(z)) = \ln(2z) - \ln 2 + O(2^{-1022})$ avoids subnormal halving
loss.
