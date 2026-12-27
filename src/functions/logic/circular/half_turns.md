# Half-turn circular functions and double-word reconstruction

Errors are in ulps of the exact value (`multiplier.md` notation, $u = 2^{-53}$),
for both multipliers; subnormal bounds are in ulps of the subnormal grid.
`reduction.md` gives the exact half-turn reduction, `sine.md` proves the shared
table and polynomial reconstruction, and `sine.py` certifies every bound below.

| Function / Helper | binary64 | binary32 |
|---|---|---|
| `sin_pi`, `cos_pi` | $\le 0.5 + 2^{-7}$ ULP; subnormal results $\le 0.75 + 2^{-52}$ | $\le 0.5 + 2^{-21}$ ULP |
| `Angle::sine_cosine_double` | relative error $\le 2^{-72}$ per normalized double-word component | — |
| `Angle::sin_cos_pi_double` | component error $\le 2^{-72}$ (relative $< 2^{-100}$ for $\vert z\vert < 2^{-480}$) | — |
| `Angle::sine_cosine_versine` | $(\sin x, \cos x)$ per `sine.md`; $1 - \cos x$ relative error $\le 0.009u$ | — |
| `Angle::sine_cosine_versine_binary32` | — | binary64 $(\sin x, \cos x)$ within $2^{-45.06}$; $1 - \cos x$ within $2^{-48.5}$ |

## Half turns (`sin_pi`, `cos_pi`)

`sin_pi` and `cos_pi` evaluate at $a = |x|$ and copy the sign of $x$ onto the
sine.

- **Exact zeros and multiples of $1/2$:** An integer $a$ gives $f = 0$ and
  index $j \in \lbrace 0, 64\rbrace$ for the sine ($s = \operatorname{RN}(+0 + p) = +0$
  and $\operatorname{RN}(+0 + c) = +0$); a half-integer gives the same for the
  cosine. Other multiples of $1/2$ give $S = \pm 1$, $y_h = 0$, and the exact
  result $\pm 1$. Binary64 $|x| \ge 2^{53}$ and binary32 $|x| \ge 2^{24}$ are
  even integers: `sin_pi` returns $\pm 0$ with the sign of $x$, and `cos_pi`
  returns 1. Nonfinite operands return NaN.
- **Fast domain ($2^{-960} \le a < 2^{45}$):** `Angle::half_turns` reduces
  $\pi a = k\pi/64 + y^\ast$ with $|y_l| \le 1.54u|y^\ast|$ (`reduction.md`),
  and `sine.md`'s reconstruction yields $\delta \le 0.00743u < 2^{-7}u$, giving
  $0.5 + 2^{-7}$ ULP (binary32 narrows the binary64 reconstruction within
  $0.5 + 2^{-21}$ ULP).
- **Large domain ($2^{45} \le a < 2^{53}$):** $r = a - 2\lfloor a/2\rfloor$ is
  exact (a multiple of $2^{-7}$ in $[0, 2)$) with
  $\sin(\pi a) = \sin(\pi r)$ and $\cos(\pi a) = \cos(\pi r)$, evaluated in
  `ExtremeHalfTurns` (`Fma` or `Dekker`, bounded by `Dekker`).
- **Tiny domain ($a < 2^{-960}$):** $\cos(\pi a)$ rounds to 1. For the sine,
  $s = 2^{200}x$ is exact and normal, $\pi_h + \pi_l = 64(H + L)$ is exact,
  the product $s\pi_h$ is exact, and the low term rounds twice:
  $|P + \ell - \pi s| \le (2.07u^2 + 2^{-109.69})\pi|s| \le 2^{-104.8}\pi|s|$.
  Thus $v = \operatorname{RN}(P + \ell)$ is within $0.5 + 2^{-51.8}$ ULP, and
  $2^{-200}v$ is exact for normal results. For subnormal results
  $\operatorname{ulp}(v)2^{-200}$ is at most half a subnormal ulp, giving at
  most $0.75 + 2^{-52}$ subnormal ulps.

## Double-word reconstruction (`Angle::sine_cosine_double`)

`Angle::sine_cosine_double` returns normalized double words $(\sin x, \cos x)$
from `Angle::half_turns` ($|y^\ast| \le \rho_h = \pi/128$,
$|y_h + y_l - y^\ast| \le \epsilon_r|y^\ast|$ with $\epsilon_r = 2^{-104.8}$,
$|y_l| \le 1.54u|y^\ast|$, and either $y^\ast = 0$ or $|y^\ast| \ge 2^{-480}$ so
$r^2$ stays normal under `Dekker`). Normalizing $r = \text{Fast2Sum}(y_h, y_l)$
is exact, and `double_product_norm` on $(r, r)$ gives $r_2$ approximating
$t = (y^\ast)^2$ within $2\epsilon_r + 6u^2$ relative (`multiplier.md`).

- **Cosine increment:** $\cos y^\ast - 1 = -\tfrac12 t + c_{\text{tail}}(t) + O(t^5/10!)$
  with $c_{\text{tail}}(t) = t^2(\tfrac{1}{24} - \tfrac{t}{720} + \tfrac{t^2}{40320})$
  evaluated in binary64 from $r_{2,h}$. Its truncation error is at most
  $\rho_h^{10}/10!$ and its rounding and input error at most $16u(\rho_h^4/24)$.
  Scaling by $-1/2$ is exact, and
  $\text{Fast2Sum}(-\tfrac12 r_{2,h}, \operatorname{RN}(-\tfrac12 r_{2,l} + c_{\text{tail}}))$
  is exact because $\tfrac12|r_{2,h}| > \tfrac12 u|r_{2,h}| + |c_{\text{tail}}|$
  (or both vanish).
- **Sine factor:** With the double word `NEG_SIXTH` $= -1/6$ (error
  $< 2^{-107}$) and $s_{\text{tail}}(t) = t^2(\tfrac{1}{120} - \tfrac{t}{5040} + \tfrac{t^2}{362880})$
  evaluated in binary64, `sin_fac` forms $1 + r_2\cdot(-1/6) + s_{\text{tail}}$
  via two exact `Fast2Sum` steps, and `double_product_norm` on `(r, sin_fac)`
  gives $\sin y^\ast$ with relative error $\epsilon_{\sin r}$.
- **Recombination:** Forming $S(\cos y^\ast - 1)$ and $C\sin y^\ast$ by
  `double_product_norm` and summing $S + C\sin y^\ast + S(\cos y^\ast - 1)$
  (and symmetrically $C - S\sin y^\ast + C(\cos y^\ast - 1)$) with two `TwoSum`
  calls and a final `Fast2Sum` keeps the four low-word additions within
  $8.2u^2(|S| + |C||y^\ast|)$ (`Fast2Sum` stays exact for every $j$, including
  $S = 0$ and $C = 0$). Weighting by $W, D, V$ from `sine.md`, `sine.py`
  certifies that both returned double words have relative error below $2^{-72}$
  for both multipliers.

## Double-word half-turn evaluation (`Angle::sin_cos_pi_double`)

Given a finite normalized double word $z = z_{h} + z_{l}$, each word is
reduced modulo $2$ exactly (`0` above $2^{53}$, `hi - 2*round(hi/2)` on
$[1, 2^{53})$) and combined by `TwoSum` into $r_{h} + r_{l} \in [-1, 1]$ with
$|r_{l}| \le u|r_{h}|$.

- For $|r_{h}| < 2^{-480}$, $\cos(\pi r) = 1$ to $> 950$ bits and
  $\sin(\pi r) = \pi r$ is scaled by $2^{\pm 200}$ around `double_product_norm`
  so subnormal inputs remain exact without underflow.
- Otherwise, `Angle::half_turns(r_h).sine_cosine_double` computes
  $(\sin(\pi r_{h}), \cos(\pi r_{h}))$ within $2^{-72}$ relative per component,
  and when $r_{l} \ne 0$ the linear angle-addition correction
  $d = \pi r_{l}$ ($\vert d\vert \le \pi u$, omitted $O(d^{2}) < 2^{-102}$)
  updates $(\sin(\pi r_{h}) + \cos(\pi r_{h}) d, \cos(\pi r_{h}) - \sin(\pi r_{h}) d)$
  via `double_sum_norm` and `double_difference_norm`.

## Simultaneous sine, cosine, and versine (`Angle::sine_cosine_versine`)

`Angle::sine_cosine_versine` and `Angle::sine_cosine_versine_binary32` evaluate
$(\sin x, \cos x, 1 - \cos x)$ from one table lookup pair on $x = k\pi/64 + y + y_l$
without division, feeding `ComplexExponentialMinusOne` (`minus_one.md`).

- **Binary64 (`sine_cosine_versine`):** Forms $\sin x$ and $\cos x$ as
  unevaluated sums via the `sine.md` reconstruction, sharing $S_h y_h$ with
  the versine identity $1 - \cos x = (1 - C) + S\sin y + C(1 - \cos y)$.
  Exact `TwoSum`/`two_product` steps keep every term above $10^{-6}$ exact;
  `minus_one.md` and `minus_one.py` certify relative error $\le 0.009u$ for
  both multipliers across all $k \bmod 128$.
- **Binary32 (`sine_cosine_versine_binary32`):** Widens the binary32 reduced
  angle to binary64 and evaluates the same identity using `SINE_ODD32`,
  `SINE_EVEN[1..3]`, and both table words of $C$, giving $(\sin x, \cos x)$
  within $2^{-45.06}$ and $1 - \cos x$ within $2^{-48.5}$ relative
  (`minus_one.md`).
