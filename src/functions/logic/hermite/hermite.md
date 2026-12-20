# Real Hermite function $H_{\nu}(x)$

| Format | Bound |
|---|---|
| binary32 | $0.5 + 2^{-18}$ ULP |
| binary64 | $0.5 + 2^{-7}$ ULP |

`hermite.rs` evaluates the real Hermite function $H_{\nu}(x)$ for real argument
$x$ and real degree $\nu$, reducing to the physicists' Hermite polynomials
$H_{n}(x)$ at nonnegative integers $n$. Both `Fma` and `Dekker` multipliers are
covered. Binary32 widens operands to binary64 so that integer recurrences and
continuous saddle/asymptotic paths avoid binary32 overflow, subnormal loss, and
root cancellation while keeping the error below $0.5 + 2^{-18}$ ULP.

## Special values and domain limits

- **NaN and nonfinite degree:** $x$ NaN or $\nu$ nonfinite returns NaN.
- **Trivial degrees:** $H_{0}(x) = 1$ for every non-NaN $x$ (including
  $\pm\infty$); $H_{1}(x) = 2x$ (exact scaling by 2, preserving signed zero
  and signed overflow).
- **Infinite argument:** As $x \to +\infty$, $H_{\nu}(x) \sim (2x)^{\nu}$,
  giving $+\infty$ for $\nu > 0$ and $+0$ for $\nu < 0$. As $y = -x \to +\infty$,
  the connection identity
$$
H_{\nu}(-y) = \cos(\pi\nu)H_{\nu}(y) + \frac{\sqrt{\pi}}{\Gamma(-\nu)} e^{y^{2}} y^{-\nu - 1}\bigl(1 + O(y^{-2})\bigr)
$$
  gives $(-1)^{n}\cdot(+\infty)$ for positive integer $n$ (where $1/\Gamma(-n) = 0$
  and every binary64 $n \ge 2^{53}$ is even), $+\infty$ for $\nu < 0$, and
  $(-1)^{\lfloor\nu\rfloor + 1}\cdot(+\infty)$ for positive non-integer $\nu$.
- **Origin $x = \pm 0$:** Delegated to `HermiteContinuous::eval_zero`
  (`hermite_continuous.md`).

## Small integer degrees $n \in \lbrace 2, 3, 4, 5\rbrace$

### Degree $n = 2$

$H_{2}(x) = 4x^{2} - 2$. For $|x| \ge 2^{512}$, $4x^{2} \ge 2^{1026} > 2^{1024}$
overflows to $+\infty$; for $|x| < 2^{-512}$, $4x^{2} < 2^{-1022} \ll 2$, so
$\operatorname{RN_{53}}(4x^{2} - 2) = -2$. Otherwise `two_product(2|x|, 2|x|)`
gives the exact double word $s + s_{l} = 4x^{2}$, and `two_sum(s, -2)` produces
$d + d_{l} = s - 2$. Near the roots $\pm 1/\sqrt{2}$, $s \in [1, 4]$, so
$d_{l} = 0$ by Sterbenz's lemma and $\operatorname{RN_{53}}(d + s_{l})$ is
within $0.5$ ULP; away from $[1, 4]$, $|d| \ge \frac{1}{2}\max(s, 2)$ bounds
the rounding error of $d_{l} + s_{l}$ by $u^{2}|d|$, giving $\le 0.5 + 2^{-51}$
ULP.

### Degree $n = 3$

$H_{3}(x) = 4x(2x^{2} - 3)$. For $|x| \ge 2^{342}$, $8|x|^{3} \ge 2^{1029}$
overflows with the sign of $x$; for $|x| < 2^{-512}$, $2x^{2} < 2^{-1023}$ and
$H_{3}(x)$ rounds identically to $-12x$ (including subnormals). Otherwise
`two_product(|x|, |x|)` gives $x^{2}$ exactly, `two_sum(2 x_h, -3)` and
`fast_two_sum` form $2x^{2} - 3$ as a double word accurate to $\le 3u^{2}$
even near $x = \pm\sqrt{3/2}$ (where $2x_{h} - 3$ is exact by Sterbenz), and
multiplying by $4x$ (in double-word on $[2^{-300}, 2^{300})$ or `Wide` outside)
yields a relative error below $2^{-100}$ before final rounding.

### Degrees $n = 4, 5$

$H_{4}(x) = 4(4x^{4} - 12x^{2} + 3)$ and $H_{5}(x) = 8x(4x^{4} - 20x^{2} + 15)$.
Early bounds $|x| \ge 2^{256}$ ($n = 4$) and $|x| \ge 2^{206}$ ($n = 5$) certify
signed overflow; $|x| < 2^{-100}$ certifies $12$ and $120x$ respectively. On
$[2^{-200}, 2^{200})$, double-word evaluation of the quadratic in $u = x^{2}$
has residual error $\le 24u^{2}\max(|4u^{2}|, |c_{1}u|, |c_{0}|)$. The
acceptance test $|q| > 2^{-36}\text{scale}$ keeps the relative error before
final rounding below $24 \cdot 2^{36} u^{2} < 2^{-65}$; any point closer to an
irrational root (or outside $[2^{-200}, 2^{200})$) delegates to 256-bit `Quad`
(`hermite_cold.md`).

## Integer degrees $n \in [6, 512]$

Parity $H_{n}(-x) = (-1)^{n}H_{n}(x)$ reduces to $y = |x| > 0$. For
$y \ge 10^{60}$, $H_{6}(y) > (2y)^{6}(1 - 15/(4y^{2})) > 10^{361}$ overflows
strictly for all $n \ge 6$. For $y < 2^{-300}$, `HermiteCold::integer_quad`
avoids subnormal loss in $2y$.

On $[2^{-300}, 10^{60})$, the recurrence
$$
H_{k + 1}(y) = 2y H_{k}(y) - 2k H_{k - 1}(y), \qquad H_{0} = 1,\quad H_{1} = 2y,
$$
runs in scaled double words `(h_hi, h_lo)` rescaled by exact powers $2^{\pm 512}$
whenever magnitudes cross $2^{\pm 400}$. Because $2y$ and $2k$ are exact, each
step introduces at most $16u^{2}\max(|2y H_{k}|, |2k H_{k - 1}|)$ error. Across
$n \le 512$ steps, the backward error relative to the peak magnitude
$M = \max_{k} |H_{k}(y)|$ is below $512 \cdot 16 u^{2} = 2^{-93}$. Tracking
`peak` in the same rescaled frame and requiring $|h_{n}| > 2^{-30}\text{peak}$
guarantees relative error $< 2^{-93 + 30} = 2^{-63}$ before the single rounding
of `h1.0 + h1.1` (normal range, zero exponent shift) or `Wide::round`, giving
at most $0.5 + 2^{-10}$ ULP; any point closer to a root delegates to 256-bit
`Quad` (`hermite_cold.md`).

### Binary32 integer fast path

For binary32 integer degrees $n \in [6, 512]$ on $y \in [2^{-150}, 2^{100})$,
`eval_integer32` runs the recurrence in single binary64 words alongside the
positive majorant $b_{k + 1} = 2y b_{k} + 2k b_{k - 1}$ ($b_{0} = 1$,
$b_{1} = 2y$). While $b_{k} \le 2^{400}$, every intermediate stays finite and
normal in binary64, and each step's three roundings add at most
$3.01u(2y|h_{k}| + 2k|h_{k - 1}|)$, giving $|\hat h_{n} - h_{n}| \le 3.5 n u b_{n}$.
When $n b_{n} \le 64|\hat h_{n}|$, the relative error is below
$3.5 \cdot 64 u < 2^{-45.1}$, so rounding once to binary32 (including binary32
subnormals) stays within $0.5 + 2^{-21.1} < 0.5 + 2^{-18}$ binary32 ULP;
otherwise `eval_integer32` delegates to `eval_integer`.

## Large integer degrees $n > 512$

All zeros of $H_{n}(x)$ lie strictly inside $(-\sqrt{2n + 1}, \sqrt{2n + 1})$
and $H_{n}(x) > 0$ is strictly increasing on $[\sqrt{2n + 1}, \infty)$. For
$|x| \ge \sqrt{2n + 3}$, $H_{n}(|x|) > H_{513}(\sqrt{1029}) \gg 2^{1024}$,
certifying signed overflow $(-1)^{n}\cdot(+\infty)$ for $x < 0$ and $+\infty$
for $x > 0$. Inside $0 < |x| < \sqrt{2n + 3}$, `hermite.py` certifies that
even at the least binary64 subnormal, $|H_{513}(2^{-1074})| > 2^{1024}$;
between zeros the Plancherel–Rotach envelope exceeds $10^{662}$, so the sign
is unresolved on overflow and the kernel returns NaN.

## Final error bounds

Every finite path delivers a relative error below $2^{-60}$ before one final
IEEE rounding, giving at most $0.5 + 2^{-7}$ ULP in binary64 and
$0.5 + 2^{-18}$ ULP in binary32 (where the binary64 error is below
$2^{-29}$ binary32 ULP).
