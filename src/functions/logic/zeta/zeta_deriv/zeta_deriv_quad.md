# 256-bit `Quad` recovery for real zeta derivatives

This file proves `zeta_deriv_quad.rs`, which evaluates real $\zeta^{(n)}(x)$
in 256-bit `Quad` arithmetic (`quad.md`) on the cold zero-cancellation fallback
for $x \le -1$ ($1 \le n \le 600$) and resolves near-zero far-negative inputs
for $n = 1$ ($-2^{53} < x \le -270$).

The 256-bit constants and trapezoidal discretization bounds below are certified
in interval arithmetic by `zeta_deriv.py` on the domain $D$ defined below.

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ZetaDeriv::quad_riemann` | $x \le -1$, $1 \le n \le 600$, $(1 - x, n) \in D$ | total error $\le 2^{-(A - 5)}E_{\text{Quad}}$ (aliasing $\le 2^{-A}$ of $2\int\lvert f_{n}\rvert \le 32E_{\text{Quad}}$, arithmetic $\le 2^{-219}E_{\text{Quad}}$, truncation $\le 2^{-256}E_{\text{Quad}}$) |
| `ZetaDeriv::quad_separation_bits` | $x \le -1$, $1 \le n \le 600$ | returns `Some(A - 62)` on $(1 - x, n) \in D$ and `None` outside $D$ |
| `ZetaDeriv::quad_far_neg_first` | $-2^{53} < x \le -270$, $n = 1$ | exact signed overflow or $\le 0.5 + 2^{-40}$ ULP when separated past $2^{-205}$; `NaN` otherwise |

Here $E_{\text{Quad}} = 2h\sum_{k}(\lvert\operatorname{Re}T_{k}\rvert + \lvert\operatorname{Im}T_{k}\rvert)$
is the sum-absolute trapezoidal envelope over kept terms $T_{k}$, whose binary
exponent is returned alongside the integral value, and the certified domain $D$
($w = 1 - x \ge 2$) is:

| $n$ range | $w = 1 - x$ range | strip $d$ | alias bits $A$ | gate bits $A - 62$ |
|---|---|---|---|---|
| $1 \le n \le 35$ | $w \le 12$ | $1.4$ | $110$ | $48$ |
| $36 \le n \le 100$ | $w \le 110$ | $1.0$ | $111$ | $49$ |
| $101 \le n \le 160$ | $w \le 64$ | $1.0$ | $114$ | $52$ |
| $161 \le n \le 200$ | $w \le 16$ | $1.0$ | $114$ | $52$ |
| $201 \le n \le 300$ | $w \le 260$ | $0.8$ | $111$ | $49$ |
| $301 \le n \le 400$ | $w \le 146$ | $0.8$ | $98$ | $36$ |
| $401 \le n \le 500$ | $w \le 18$ | $0.8$ | $103$ | $41$ |
| $501 \le n \le 600$ | $w \le 6$ | $0.8$ | $116$ | $54$ |

## Differentiated reflection-Mellin integral

For every real $x < 0$, substituting the Mellin integral at $1 - x > 1$
(DLMF 25.5.1 with $u = 2\pi e^{t}$) into the reflection formula (DLMF 25.4.2)
cancels $\Gamma(1 - x)$ and $(2\pi)^{x - 1}$:

$$
\zeta(x) = 2\sin\Bigl(\frac{\pi x}{2}\Bigr)
\int_{-\infty}^{\infty}\frac{e^{(1 - x)t}}{e^{2\pi e^{t}} - 1}\thinspace dt.
$$

Differentiating $n \ge 1$ times under the integral sign yields

$$
\zeta^{(n)}(x) = 2(-1)^{n}\operatorname{Im}\Bigl[e^{i\pi x/2}
\int_{-\infty}^{\infty}f_{n}(t; x)\thinspace dt\Bigr], \qquad
f_{n}(t; x) = \frac{(t - i\pi/2)^{n}\thinspace e^{(1 - x)t}}{e^{2\pi e^{t}} - 1}.
$$

### Analytic strip and trapezoidal error

The denominator $e^{2\pi e^{t}} - 1$ vanishes at $2\pi e^{t} = 2\pi i k$
($k \in \mathbb{Z} \setminus \lbrace 0 \rbrace$), so its poles lie on
$\operatorname{Im} t = \pm\pi/2$ with $\operatorname{Re} t = \ln|k| \ge 0$.
At $t = +i\pi/2$ ($k = 1$), the factor $(t - i\pi/2)^{n}$ cancels the simple
pole for every $n \ge 1$, leaving $f_{n}$ analytic throughout $|\operatorname{Im} t| < \pi/2$.

With $w = 1 - x \ge 2$, step $h \in \lbrace 1/16, 1/32, 1/64 \rbrace$ by tier
($n \le 35$, $n \le 200$, else), $\xi_{1} = 2\pi/h$, and strip half-width
$d < \pi/2$ from the table above, Poisson summation gives the alias sum
$\sum_{m \ne 0}\widehat{f_{n}}(m\xi_{1}; x)$. Shifting mode $m$ to
$\operatorname{Im} t = -\operatorname{sgn}(m)d$ crosses no pole, giving

$$
\lvert\widehat{f_{n}}(\xi; x)\rvert \le e^{-\lvert\xi\rvert d} S,
\qquad
S = \int_{-\infty}^{\infty}\max\lbrace\lvert f_{n}(t - id; x)\rvert, \lvert f_{n}(t + id; x)\rvert\rbrace\thinspace dt.
$$

The $+id$ line is dominated by the $t - id$ bound because
$\lvert t - i(\pi/2 - d)\rvert \le \lvert t - i(\pi/2 + d)\rvert$ with the same
denominator lower bound $e^{2\pi e^{t}\cos d} - 1$. Summing over $m \ne 0$
contributes $2e^{-\xi_{1}d}/(1 - e^{-\xi_{1}d}) \le 2^{2}e^{-\xi_{1}d}$
(since $\xi_{1}d \ge 80$).

On the strip line, setting $c = 2\pi\cos d$, $B = \pi/2 + d$, and $v = ce^{t}$,

$$
\lvert f_{n}(t - id; x)\rvert \le
\frac{((\ln(v/c))^{2} + B^{2})^{n/2} (v/c)^{w}}{e^{v} - 1},
\qquad
\int\lvert f_{n}(\cdot - id)\rvert \le S_{0} + S_{1} + (\text{$+id$ analogue}),
$$

split at $v = 1$ into $S_{0}$ ($v < 1$) and $S_{1}$ ($v \ge 1$). The real
envelope $2\int\lvert f_{n}(t; x)\rvert\thinspace dt \ge R_{0} + R_{1}$ is
split identically at $v_{0} = 2\pi e^{t} = 1$, so
$\text{alias}/(2\int\lvert f_{n}\rvert) \le 2^{2}e^{-\xi_{1}d}\max(S_{0}/R_{0}, S_{1}/R_{1})$.
Each ratio is certified in `zeta_deriv.py` over $w$-cells of width $1$ ($w < 64$)
or $2$ and every integer $n$ in $D$:

- **$S_{0}/R_{0}$:** With $\lambda = w - 1$, $C_{1} = B + \ln c$, and
  $C_{0} = \pi/2 + \ln(2\pi)$, using $(\ln^{2} + B^{2})^{n/2} \le (\lvert\ln\rvert + B)^{n}$,
  $1/(e^{v} - 1) \le 1/v$ on $S_{0}$, and $v/(e^{v} - 1) \ge e^{-1}$ on $R_{0}$,

$$
\frac{S_{0}}{R_{0}} \le \Bigl(\frac{2\pi}{c}\Bigr)^{w} e \cdot 2^{n/2}
\frac{\sum_{k \le n}(\lambda C_{1})^{k}/k!}{\sum_{k \le n}(\lambda C_{0})^{k}/k!},
$$

  bounding the Poisson sums above by $\min(e^{x}, (n + 1)\max_{k}x^{k}/k!)$ and
  below by their largest term; the $-(n + 1)\ln\lambda$ factors cancel in the ratio.

- **$S_{1}$:** Bounded crudely on $1 \le v \le ce$ ($t < 1$). On $v \ge ce$
  ($L = \ln(v/c) \ge 1$), the log-integrand
  $\varphi(v) = (w - 1)\ln v - v - \ln(1 - e^{-v}) + \frac{n}{2}\ln(L^{2} + B^{2}) - w\ln c + \ln 2$
  is concave:
  $\varphi''(v) = v^{-2}[-(w - 1) + (v/(2\sinh(v/2)))^{2} + n(1 - L - 2L^{2}/(L^{2} + B^{2}))/(L^{2} + B^{2})] \le -(w - 2)/v^{2} \le 0$.
  The tangent at $v_{0} = \gamma v^{\ast}$ (first $\gamma \in \lbrace 1.05, 1.1, 1.2, 1.4, 1.7, 2.2, 3.0 \rbrace$
  with $\varphi'(v_{0}) < 0$ certified) bounds the tail by
  $\exp(\varphi(v_{0}) - \varphi'(v_{0})v_{0})/\lvert\varphi'(v_{0})\rvert$.

- **$R_{1}$:** Bounded below by the larger of the left-edge interval
  $t \in [-\ln(2\pi), -\ln(2\pi) + 0.01]$ and the positive-peak interval
  $t \in [\ln(w/(2\pi)), \ln(w/(2\pi)) + 0.01]$, using the certified slope bounds
  $0.32n + 2.1w + 1$ and $0.32n + w + 8$ from $\lvert nt/(t^{2} + (\pi/2)^{2})\rvert \le n/\pi$
  and $ue^{u}/(e^{u} - 1) \le 1 + u$.

Across $D$, `zeta_deriv.py` certifies
$\max(S_{0}/R_{0}, S_{1}/R_{1}) \cdot 2^{2}e^{-\xi_{1}d} \le 2^{-A}$ per tier
(at least $98$ bits throughout $D$).

### Truncation, skipped terms, and envelope

Scanning inward from both tails and truncating where
$\lvert f_{n}(t; x)\rvert < e^{-195}M_{\text{peak}}$ retains bimodal peaks.
Because `approx_log_mag` has error $< 0.01$ nat, every omitted point outside
the bracket satisfies $\lvert f_{n}\rvert \le e^{-194}M_{\text{peak}}$.

On $(-\infty, -a]$ ($a = \pi/2$), $\log\lvert f_{n}\rvert$ is concave with
slope $\ge (w - 1)/2 - 0.01$ once $|t| \ge \max(2a, 2n/(w - 1), 8)$, bounding
the left tail by $2.1e^{\text{cutoff}}$ plus a middle stretch of length
$\le 1200$. On $[a, \infty)$, $-\log\lvert f_{n}\rvert'' \ge \Psi(2\pi e^{t}) \ge 29$
(with $\Psi(u) = \frac{ue^{u}}{e^{u} - 1}(1 - \frac{u}{e^{u} - 1})$) bounds the
right tail by $(2\sqrt{2/29} + e^{-1}/7.6)e^{\text{cutoff}}$, and $[-a, a]$
contributes $\le \pi e^{\text{cutoff}}$, for total outside integral
$\le 1210e^{-194}M_{\text{peak}}$.

At most $64642$ in-bracket grid points are skipped (each $\le e^{-199}M_{\text{peak}}$),
and the outside grid sum is $\le 128 \cdot 1210e^{-194}M_{\text{peak}}$. Since
the peak lies at $t < 5$ with $\lvert\log\lvert f_{n}\rvert''\rvert < 1245$ on
$|t| \le 5$, the nearest grid node is within $e^{-1}M_{\text{peak}}$, giving
$E_{\text{Quad}} \ge 2h e^{-1}M_{\text{peak}} \ge M_{\text{peak}}/87$ and total
truncation $\le 155008e^{-194}M_{\text{peak}} \le 2^{-256}E_{\text{Quad}}$.

On each of the four monotone segments, trapezoid–integral comparison gives
$\int_{I}\lvert f_{n}\rvert \le h\sum_{I}\lvert f_{n}\rvert + 2hM_{\text{peak}}$
with $M_{\text{peak}} \le e h^{-1}(h\sum\lvert f_{n}(kh)\rvert)$, yielding
$2\int\lvert f_{n}\rvert \le (1 + 6e)E_{\text{Quad}} < 32E_{\text{Quad}}$.

Each 256-bit constant in `ZETA_DERIV_QUAD_CONSTS` ($\pi/2$, also scaled to
$2\pi$, $\ln 2$, and $\ln(2\pi)$) is certified within $2^{-255}$ relative error,
and each `Quad` exponential, `expm1`, half-turn reduction, and complex integer
power keeps relative error below $2^{-240}$. Over at most $64642$ terms with
$E_{\text{Quad}} \ge \sum\lvert T_{k}\rvert/32$, accumulated arithmetic error
is $\le 64642 \cdot 32 \cdot 2^{-240}E_{\text{Quad}} \le 2^{-219}E_{\text{Quad}}$.

### Acceptance gate

`quad_riemann` accumulates the sum-absolute envelope $E_{\text{Quad}}$ over all
kept terms and returns its binary exponent `env_exp`. Callers accept the value
only when `quad_separation_bits(x, n)` returns `Some(A - 62)` (i.e.
$(1 - x, n) \in D$) and the value exponent is at least `env_exp - (A - 62)`;
otherwise they return `NaN`.

Converting the per-tier alias bound $2^{-A}(2\int\lvert f_{n}\rvert)$ via
$2\int\lvert f_{n}\rvert \le 32E_{\text{Quad}}$ yields total error
$\le 2^{-(A - 5)}E_{\text{Quad}}$ (arithmetic and truncation are negligible):

$$
\frac{\lvert\text{value}\rvert}{E_{\text{Quad}}} > 2^{-(A - 61)}, \qquad
\text{relative error} \le \frac{2^{-(A - 5)}}{2^{-(A - 61)}} = 2^{-56},
$$

guaranteeing $\le 0.5 + 2^{-3}$ ULP after binary64 rounding.

## Far-negative first derivative

For $n = 1$ and $x \le -270$ ($w = 1 - x \ge 271$), differentiating
$\zeta(x) = G(x)\sin(\pi x/2)$ (DLMF 25.4.2) gives

$$
\zeta'(x) = G(x)\Bigl(\frac{\pi}{2}\cos\frac{\pi x}{2} - A(x)\sin\frac{\pi x}{2}\Bigr),
\qquad
A(x) = \psi(w) - \ln(2\pi) + \frac{\zeta'(w)}{\zeta(w)}.
$$

Since $w \ge 271$, $|\zeta'(w)/\zeta(w)| < 2^{-270}$ and the 12-term Stirling
digamma series (DLMF 5.11.2) leaves remainder below $2^{-260}$.

Evaluating the bracket in 256-bit `Quad` yields error below $2^{-235}$;
whenever the bracket exceeds $2^{-205}$ its sign is certified, returning signed
infinity when $\log_{2}G(x) + e_{\text{bracket}} > 1040$ and rounding the
`Quad` product $G(x) \cdot \text{bracket}$ once (with $\ln\Gamma(w)$ via
DLMF 5.11.1) otherwise. Below $2^{-205}$ the helper returns `NaN`.
