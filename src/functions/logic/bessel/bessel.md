# Real Bessel functions $J_{\nu}(x)$, $Y_{\nu}(x)$, $I_{\nu}(x)$, and $K_{\nu}(x)$

| Format | Bound |
|---|---|
| binary32 | $0.5 + 2^{-18}$ ULP |
| binary64 | $0.5 + 2^{-7}$ ULP |

`bessel.rs` dispatches the four real Bessel functions for continuous real order
$\nu$ and real argument $x$ across `bessel_zero_one.rs`, `bessel_ordinary.rs`,
`bessel_modified.rs`, and `bessel_quad.rs`. Both `Fma` and `Dekker` multipliers
are covered. Binary32 widens both operands to binary64 and narrows once,
keeping every finite result (including binary32 subnormals) within
$0.5 + 2^{-18}$ ULP.

## Validation and special values

Any NaN operand or nonfinite order $\nu = \pm\infty$ returns NaN. For finite
real $\nu$:

| Function | At $x = \pm 0$ | At $x < 0$ | At $x = +\infty$ | At $x = -\infty$ |
|---|---|---|---|---|
| $J_{\nu}$ | $1$ ($\nu = 0$), $\pm 0$ (odd int), $+0$ (even int or $\nu > 0$), $(-1)^{\lfloor -\nu\rfloor}\infty$ ($\nu < 0$ non-int) | $(-1)^{n}J_{n}(-x)$ (int $n$), else NaN | $+0$ | $+0$ (int $n$), else NaN |
| $Y_{\nu}$ | $-\infty$ ($\nu \ge 0$), $+0$ (neg. half-int), $-\operatorname{sgn}(\cos\pi\nu)\infty$ (other $\nu < 0$) | NaN | $+0$ | NaN |
| $I_{\nu}$ | $1$ ($\nu = 0$), $\pm 0$ (odd int), $+0$ (even int or $\nu > 0$), $(-1)^{\lfloor -\nu\rfloor}\infty$ ($\nu < 0$ non-int) | $(-1)^{n}I_{n}(-x)$ (int $n$), else NaN | $+\infty$ | $(-1)^{n}\infty$ (int $n$), else NaN |
| $K_{\nu}$ | $+\infty$ | NaN | $+0$ | NaN |

For $J_{n}(\pm 0)$ with odd integer $n$, $J_{n}(x) \sim (x/2)^{n}/n!$ preserves
the sign of $x$ for $n > 0$ and $-x$ for $n < 0$ (since $J_{-n} = (-1)^{n}J_{n}$);
for $I_{n}(\pm 0)$ with odd integer $n$, $I_{-n} = I_{n}$ preserves the sign of
$x$ for both signs of $n$.

## Final error bounds

Every finite output in the proved domain delivers a relative error below
$2^{-60}$ before one final IEEE rounding (binary64 subnormals included via
`Wide::round` and `Quad::round`), giving at most $0.5 + 2^{-7}$ ULP in binary64
and $0.5 + 2^{-18}$ ULP in binary32:

- **$I_{\nu}(x)$ and $K_{\nu}(x)$:** Proved across the full real domain
  ($x > 0$ and all finite $\nu$; plus $x < 0$ for integer $\nu$ on $I_{n}$),
  returning NaN only if negative non-integer $I_{-\alpha}$ cancels beyond 190
  bits in 256-bit `Quad` (`bessel_modified.md`).
- **$J_{\nu}(x)$ and $Y_{\nu}(x)$:** Proved for all finite $x > 0$ (up to
  `f64::MAX`, plus $x < 0$ for integer $\nu$ on $J_{n}$) whenever
  $|\nu| \le 512$, as well as $|\nu| > 512$ in the Hankel asymptotic and
  strict Debye underflow/overflow regimes (`bessel_ordinary.md`,
  `bessel_quad.md`), returning NaN outside that proved gate or if a zero
  cancels beyond 190 bits in 256-bit `Quad`.
