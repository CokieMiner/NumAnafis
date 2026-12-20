# Cold 256-bit `Quad` and `FixedPower` Hermite helpers

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `integer_quad` | $y > 0$, integer $n \le 512$ | $\le 0.5 + 2^{-18}$ ULP (binary64) |
| `pos_upward_quad` | $x > 0$, $0 < \nu \le 512$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `pos_1f1_quad` | finite nonzero $x$, $0 < \nu \le 320$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `neg_saddle_huge` | $p \ge 16$, $\vert x\vert \ge 2^{200}$ or $p \ge 2^{24}$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |

`hermite_cold.rs` provides the high-precision cold paths invoked when the
fast double-word or `Wide` paths encounter deep root cancellation or
large-parameter exponent cancellation. All helpers use `Dekker` so only one
cold instantiation is emitted.

## 256-bit `Quad` building blocks

- **`quad_exp`:** Reduces $z = k\ln 2 + r$ with
  $k = \operatorname{round}(z / \ln 2)$ and certified 256-bit
  `HERMITE_LN_2_QUAD` (error $< 2^{-256}$, `hermite.py`), halves four times
  to $w = r / 16$ ($|w| < 0.0217$), evaluates $\sum_{j = 0}^{30} w^{j}/j!$
  by exact integer-scaled Horner's rule (`30! < 2^109 < 2^256`) with one
  `Quad::recip`, squares four times, and scales by $2^{k}$. `hermite.py`
  certifies truncation $< 2^{-284}$; total relative error is $< 2^{-248}$.
- **`quad_expm1_sub`:** On $|s| < 1/4$, evaluates
  $e^{s} - 1 - s = s^{2}\sum_{j = 0}^{42} s^{j}/(j + 2)!$ by exact
  integer-scaled Horner's rule (`44! < 2^182 < 2^256`, certified truncation
  $< 2^{-260}$) with zero cancellation; for $|s| \ge 1/4$, evaluates
  $e^{s} - 1$ and $e^{s} - 1 - s$ from `quad_exp` with at most 4 bits of
  cancellation.

## Unnormalized `Quad` saddle-point base (`quad_saddle_unnorm`)

For $q \in (32, 34)$ and $x \ge 0$, let $t_{0} = q / (x + \sqrt{x^{2} + 2q})$,
$N = 2t_{0}^{2} + q$, $\sigma = N^{-1/2}$, and
$$
C = \frac{t_{0}^{q} e^{t_{0}^{2} - q} \sigma}{\Gamma(q)}.
$$
Then
$$
\frac{H_{-q}(x)}{C} = \int_{-\infty}^{\infty} e^{\psi(u)}\thinspace du, \qquad
\frac{H_{-q - 1}(x)}{C} = \frac{t_{0}}{q} \int_{-\infty}^{\infty} e^{\psi(u) + \sigma u}\thinspace du,
$$
where $\psi(u) = -t_{0}^{2}(e^{\sigma u} - 1)^{2} - q(e^{\sigma u} - 1 - \sigma u) \le 0$.
Evaluating both integrals simultaneously by the trapezoidal rule at $h = 1/8$
truncated at $\psi(u) < -180$ has certified discretization error $< 2^{-242}$
and tail truncation $< 2^{-255}$ (`hermite.py`), so both unnormalized base
values carry relative error $< 2^{-240}$. The shared positive scalar $C$ is
evaluated once in `Wide` (relative error $< 2^{-94}$).

## Cold recurrences and Kummer $M$ series

- **`integer_quad`:** Runs $H_{k + 1} = 2y H_{k} - 2k H_{k - 1}$ in `Quad`
  for $n \le 512$ with exact operands $2y$ and $2k$; even 180 bits of root
  cancellation leave $> 65$ bits before `Quad::round`.
- **`pos_upward_quad`:** Shifts from $q = 32 - \alpha \in (32, 33)$ up by
  $32 + m$ steps in `Quad` (zero envelope swelling on $x > 0$), converts once
  with `Quad::to_wide`, and multiplies by $C$.
- **`pos_neg_1f1_quad` and `pos_tiny_pos_quad`:** For $\nu \ge 2^{-140}$,
  steps $H_{\mu + 1}(0) = -2\mu H_{\mu - 1}(0)$ from $q \in (32, 33)$ at
  $x = 0$ in `Quad` (pure multiplications, zero cancellation) to obtain
  $(H_{\nu}(0)/C, H_{\nu}'(0)/C)$ to $> 235$ bits; for $\nu < 2^{-140}$,
  uses $c_{0} = 1$ and $c_{1} = \nu\sqrt{\pi}$ (`HERMITE_SQRT_PI_QUAD`) to
  $> 139$ bits. Both Kummer $M$ sums run in `Quad` and the acceptance gate
  requires `cancel <= 195` for finite outputs ($> 60$ bits remaining) and
  `cancel < 225` for certified overflow signs.

## Large-parameter negative-degree frontier (`neg_saddle_huge`)

For $p \ge 16$ and $x \ge 0$ with $x \ge 2^{200}$ or $p \ge 285$, $H_{-p}(x)$
strictly underflows to $+0$. For $x = -y < 0$ and $16 \le p < 2^{24}$ with
$y \ge 2^{200}$, $t_{0}^{2} \ge 2^{400}$ strictly overflows to $+\infty$.

For $p \ge 2^{24}$ and $x = -y < 0$, $t_{0} = (y + \sqrt{y^{2} + 2p})/2$ is
formed in `Quad`. Outside $4p \le t_{0}^{2} \le 2048p$,
$\Phi(t_{0}) = t_{0}^{2} + p\ln(t_{0}/p)$ lies strictly beyond $\pm 6 \cdot 10^{7}$,
certifying $+\infty$ or $+0$. Inside the frontier band, writing
$t_{0} = h_{0}(1 + \delta)$ with $h_{0} = \operatorname{RN_{53}}(t_{0})$ and
$|\delta| \le 2^{-53}$,
$$
\Phi(t_{0}) = p\ln h_{0} - p\ln p + \bigl(t_{0}^{2} + p\ln(1 + \delta)\bigr)
$$
evaluates $\ln(1 + \delta)$ to 5 terms ($< 2^{-260}$) in `Quad` and feeds all
256 bits of $t_{0}^{2} + p\ln(1 + \delta)$ via five exact binary64 chunks into
`FixedPower`, eliminating exponent cancellation across the full 1088-bit
integer window. For $N \ge 2^{70}$, the normalized saddle integral equals $1$
within $2^{-68}$; for $2^{24} \le N < 2^{70}$, the trapezoidal sum at
$h = 5/16$ evaluates it directly. One final `Power::exponential_wide` call
gives $\le 0.5 + 2^{-7}$ ULP.
