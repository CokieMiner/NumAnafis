# Continuous-degree real Hermite kernels

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `HermiteContinuous::eval_zero` | $x = \pm 0$, finite nonzero $\nu$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `HermiteContinuous::eval` | finite nonzero $x$, $\nu < 0$ or non-integer $\nu > 0$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |

`hermite_continuous.rs` evaluates $H_{\nu}(\pm 0)$ and continuous-degree
$H_{\nu}(x)$ across every real regime using `Wide`, `Gamma::lgamma`,
`Angle::half_turns`, `HermiteSaddle`, and `HermiteCold`.

## Origin evaluation $H_{\nu}(\pm 0)$

By definition,
$$
H_{\nu}(0) = \frac{2^{\nu}\sqrt{\pi}}{\Gamma((1 - \nu)/2)}, \qquad
H_{\nu}'(0) = -\frac{2^{\nu + 1}\sqrt{\pi}}{\Gamma(-\nu/2)}.
$$
- At odd positive integers $\nu = 2k + 1$ ($\nu < 2^{53}$), $H_{2k + 1}(0) = 0$
  with derivative sign $(-1)^{k}$, so `eval_zero` returns
  $\operatorname{copysign}(0, (-1)^{k} x)$.
- For $\nu \le -285$, `hermite.py` certifies
  $0 < H_{\nu}(0) \le H_{-285}(0) < 2^{-1076}$, which strictly underflows to $+0$.
- For non-odd-integer binary64 $\nu \ge 279$, `hermite.py` certifies
  $|H_{\nu}(0)| \ge |H_{279 + 2^{-44}}(0)| > 2^{1024}$, overflowing with the
  sign of $\cos(\pi\nu/2)$ via exact modulo-2 reduction of $\nu/2$ on
  $[279, 2^{53})$ and exact integer parity for $\nu \ge 2^{53}$.
- On $(-285, 279)$, `origin_c0` and `origin_c1` evaluate $H_{\nu}(0)$ and
  $H_{\nu}'(0)$ in `Wide` to $> 95$ bits: for $|\nu| < 2^{-110}$, $c_{0} = 1$
  and $c_{1} = \nu\sqrt{\pi}$ directly; for $\nu < 0$, `Gamma::lgamma` with
  $1/\Gamma(p/2) = (p/2)/\Gamma(1 + p/2)$ on $p < 1$; for $\nu > 0$, Euler
  reflection
$$
\frac{1}{\Gamma((1 - \nu)/2)} = \frac{\cos(\pi\nu/2)}{\pi}\Gamma\left(\frac{1 + \nu}{2}\right), \qquad
-\frac{1}{\Gamma(-\nu/2)} = \frac{\sin(\pi\nu/2)}{\pi}\Gamma\left(1 + \frac{\nu}{2}\right)
$$
  through `Angle::half_turns` (zero loss near poles or zeros).

## Negative degrees $\nu = -p < 0$

$H_{-p}(x) > 0$ everywhere with no real zeros:
- $x > 0$ and $p \ge 285$: $0 < H_{-p}(x) < H_{-p}(0) < 2^{-1076} \implies +0$.
- $p \ge 16$: `HermiteSaddle::eval` (`hermite_saddle.md`).
- $0 < p < 16$, $x = -y < 0$:
  - $y < 12.65$: all-positive Kummer $M$ power series $E_{-p}(y) + |O_{-p}(y)|$
    in `Wide` (zero cancellation, relative error $< 2^{-94}$).
  - $y \ge 12.65$: connection asymptotic `small_neg_asymp` (below).
- $0 < p < 16$, $x > 0$:
  - $x \ge 12$: Olver alternating asymptotic `olver_pos` ($x^{2} \ge 144 > 2p + 90$,
    remainder strictly bounded by the first omitted term $< 2^{-97}$).
  - $x \le 1$: `Wide` power series `series_1f1_wide` when cancellation is at
    most 4 bits, otherwise `HermiteSaddle::shifted_pair`.
  - $1 < x < 12$: `HermiteSaddle::shifted_pair` ($q = p + 16$ in exact double
    words and 16 all-positive upward steps).

## Positive non-integer degrees $\nu > 0$

### Large degrees $\nu > 512$

For $x \ge \sqrt{2\nu + 3}$, $H_{\nu}(x) > H_{512}(\sqrt{1027}) \gg 2^{1024}$
overflows to $+\infty$. For $x \le -2\sqrt{\nu}$, `hermite.py` certifies that
the $e^{x^{2}}$ connection term strictly dominates $|\cos(\pi\nu)H_{\nu}(-x)|$
by more than $e^{250}$, giving $(-1)^{\lfloor\nu\rfloor + 1}\cdot(+\infty)$.
Inside the turning strip the oscillatory envelope exceeds $10^{662}$ and the
unresolved overflow sign returns NaN.

### Positive argument $x > 0$, $0 < \nu \le 512$

- **Asymptotic regime** $x \ge 10$ and
  $x^{2} \ge \max(2\nu + 90, \nu^{2}/16)$: Olver's asymptotic expansion
$$
H_{\nu}(x) = (2x)^{\nu} \sum_{k = 0}^{K - 1} \frac{\prod_{j = 0}^{2k - 1}(j - \nu)}{k!\thinspace(-4x^{2})^{k}} + R_{K}
$$
  is strictly alternating once $2k > \nu$ with $|R_{K}| \le |T_{K}| < 2^{-100}$,
  while $x^{2} \ge \nu^{2}/16$ keeps internal swelling below 10 bits in `Wide`.
- **Small degree $0 < \nu < 1/2$:** On $x \le 5$, `series_1f1_wide` runs when
  cancellation is at most 32 bits; otherwise (and on $5 < x < 10$),
  `HermiteCold::pos_tiny_pos_quad` evaluates in 256-bit `Quad` without
  subtracting $\nu$ from $1$.
- **Recurrence regime $1/2 \le \nu \le 512$:** Sets $m = \lceil\nu\rceil \in [1, 512]$
  and $\alpha = \nu - m \in (-1, 0)$ (exact by Sterbenz's lemma since
  $\nu \ge m/2$). Starts from $(H_{\alpha - 1}(x), H_{\alpha}(x))$ in `Wide`
  via `neg_pair_wide` and runs $m$ upward steps
  $H_{\mu + 1}(x) = 2x H_{\mu}(x) - 2\mu H_{\mu - 1}(x)$ (zero envelope
  swelling on $x > 0$). If final root cancellation exceeds 32 bits,
  `HermiteCold::pos_upward_quad` resolves it in 256-bit `Quad`.

### Negative argument $x = -y < 0$, $0 < \nu \le 512$

- **Connection asymptotic** ($\nu \le 16$, $y \ge 12.65$, also shared with
  $-16 < \nu < 0$): For $y \ge 40$, $y^{2} - 17\ln y - 744 > 793 > 715$
  certifies strict overflow with the sign of $1/\Gamma(-\nu)$ for every nonzero
  binary64 $\nu \in (-16, 16)$. On $12.65 \le y < 40$,
$$
H_{\nu}(-y) = \cos(\pi\nu)H_{\nu}(y) + \frac{\sqrt{\pi}}{\Gamma(-\nu)} e^{y^{2}} y^{-\nu - 1} F_{2,0}\left(\frac{\nu + 1}{2}, \frac{\nu + 2}{2}; \frac{1}{y^{2}}\right)
$$
  truncates $F_{2,0}$ at its minimal term ($< 2^{-100}$ on $y^{2} \ge 160$).
  If $\nu > 0$ and the two terms cancel by more than 32 bits near an extra
  zero, `HermiteCold::pos_neg_1f1_quad` resolves the sum in 256-bit `Quad`.
- **High-order overflow** ($\nu > 320$, or $y \ge \max(28.5, 2\sqrt{\nu})$):
  for $y \ge \max(28.5, 2\sqrt{\nu})$, the $e^{y^{2}}$ term strictly dominates
  and exceeds $2^{1024}$, giving $(-1)^{\lfloor\nu\rfloor + 1}\cdot(+\infty)$;
  inside $-2\sqrt{\nu} < x < 0$ with $\nu > 320$, the envelope exceeds
  $10^{380}$ and the unresolved oscillatory sign returns NaN.
- **Convergent Kummer $M$ series** ($0 < \nu \le 320$,
  $y < \max(28.5, 2\sqrt{\nu})$): evaluates $E_{\nu}(y) - O_{\nu}(y)$ in `Wide`
  when total internal and final cancellation is at most 32 bits, and delegates
  to `HermiteCold::pos_neg_1f1_quad` otherwise.
