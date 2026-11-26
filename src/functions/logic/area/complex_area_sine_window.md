# Complex inverse sines: fast path

Errors are in ulps of the exact value, per part (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. `complex_area_sine_window.py` certifies
the error sums used below, with the models of `complex.py` (`log.py`) and
`arctangent.py`. $E$, $H$, $Q$, $P$, $M$, their forms at $1/z$, and the
conditioning of the parts are those of `complex_area_sine.md` (Formulas).

| Format | Bound |
|---|---|
| binary64 | $\le 0.5 + 2^{-8}$ ULP for the angle, $\le 0.5 + 2^{-7}$ for the logarithmic part |
| binary32 | $\le 0.5 + 2^{-20}$ ULP for the angle, $\le 0.5 + 2^{-18}$ for the logarithmic part |

`Window::parts` takes $a, b \in [2^{-240}, 2^{240})$, below $2^{120}$ at $1/z$;
`Window::parts32` takes nonzero binary32 $a$ and $b$, below $2^{124}$ at $1/z$.

## Double words

**$E$.** The exact squares $a^2 = s + e$, $b^2 = o + f$, and $ab = p + p_{e}$
(all at least $2^{-480}$) give $k = 1$, or at $1/z$ the `TwoSum`
$s + o = n + n_{e}$, $n_{l} = \operatorname{RN}(n_{e} + \operatorname{RN}(e + f))$,
the exact square $n^2 = k + k_{e}$, and
$k_{l} = \operatorname{RN}(2nn_{l} + k_{e})$ (two roundings for `Dekker`):
$|z|^4 = k + k_{l} + \Delta$ with $|k_{l}| \le 5.03uk$ and
$|\Delta| \le 15u^2k$ (`Fma`) or $19u^2k$ (`Dekker`).

`TwoSum` gives $k - s = d + d_{e}$ and $d + o = m + m_{e}$, so
$E = m + m_{e} + d_{e} + k_{l} - e + f + \Delta$. The code forms
$\ell = \operatorname{RN}(\operatorname{RN}(d_{e} + m_{e}) + \operatorname{RN}(\operatorname{RN}(k_{l} + f) - e))$,
with $k_{l} = -0$ at $z$, and `TwoSum` of $m$ and $\ell$, a double word
$E' = E_{h} + E_{l}$ with $|E_{l}| \le u|E_{h}|$. Its error is at most
$u(2 + u)T$ at $z$ and $3.01uT$ at $1/z$ for
$T = |d_{e}| + |m_{e}| + |k_{l}| + |e| + |f|$, plus $|\Delta|$.

Let $\delta = |z - 1|$ ($a, b \ge 0$). Since $|1 \pm z| \ge |1 \pm a|$ and
$|1 \pm z| \ge b$, $H \ge |1 - a^2|$ and $H \ge b^2$; at $1/z$ the reference is
$\tilde H = |z|^2H$.

- For $\delta \ge \tau = 2^{-25}$, each low term is at most $u$ times an
  operand of its sum: $T \le u(2 + 3|z|^2)(1 + 3u)$ at $z$ and
  $T \le u(7.03|z|^4 + 4|z|^2)(1 + 8u)$ at $1/z$. With
  $|z - 1| \ge ||z| - 1|$ and $|z + 1| \ge \max(1, |z|)$, $H \ge 1/2$ for
  $|z| \le 1/2$, $H \ge |z|^2/2$ for $|z| \ge 2$, and $H \ge \tau$ in between.
- For $\delta < \tau$, $a \in (1 - \tau, 1 + \tau)$ and $b < \tau$. Then
  $1 - s$ and $k - s$ are exact (Sterbenz), so $d_{e} = 0$; $2a - 1$ is a
  binary64 value, so $|e| \le (a - 1)^2 \le \delta^2$; and $|f| \le u\delta^2$.
  At $1/z$, TwoSum's error is at most the smaller term, $|n_{e}| \le o$;
  $|n - 1| \le 2\delta + 3.01\delta^2$ and $2n - 1$ is a binary64 value, so
  $|k_{e}| \le (n - 1)^2$, $|k_{l}| \le 8.05\delta^2$, and
  $|\Delta| \le 18.2u\delta^2 + \min(4.05u^2, 4.05\delta^4)$. With
  $|m_{e}| \le u(H + 10\delta^2)$ and $H, \tilde H \ge 1.99\delta$:
  $T \le uH + 1.02\delta^2$ at $z$, $T \le u\tilde H + 9.07\delta^2$ at $1/z$,
  and $\delta^2 \le \tau H/1.99$.

So $|E' - E| \le \eta H$ with $\eta = 2^{-76.18}$ at $z$, and
$|E' - E| \le \eta\tilde H$ with $\eta = 2^{-73.32}$ at $1/z$.

**$H$ and the roots.** The exact squares of $E_{h}$ and $p$ (an $E_{h}^2$
below $2^{-969}$ moves the sum by less than $2^{-1070}$, against
$H^2 \ge 4a^2b^2 \ge 2^{-958}$), `Fast2Sum` of the larger of $E_{h}^2$ and $4p^2$,
and the four low terms rounded in turn give $H'^2 = G_{h} + G_{l}$ within
$16u^2$ (`Fma`) or $20u^2$ (`Dekker`) of $E'^2 + 4a^2b^2$, with
$|G_{l}| \le 6.01uG_{h}$. The square root of $G_{h}$, the exact residual, one
sum, and one division give $H'$.

The larger root $X = (|E'| + H')/2$ uses `Fast2Sum` ($H' \ge |E_{h}|$, as the
rounded root of a sum at least $E_{h}^2$) and two roundings, yielding

$$
\sqrt{X} \quad \text{and} \quad \frac{p + p_{e}}{\sqrt{X}}
$$

from the exact square-root residual with $\operatorname{RN}(1/\sqrt{X})$ and
`Multiplier::double_divide` (`multiplier.md`). Both roots ($\sqrt{Q}$ and
$\sqrt{P}$, ordered by the sign of $E_{h}$) are within a relative
$\varepsilon_{r} < 2^{-73}$ (including $2\eta$) and have low words at most
$7.02u$ of their high words.

**$M$ and $t$.** `Fast2Sum` on the larger of $a$ and $\sqrt{P}$ and of $b$ and
$\sqrt{Q}$, the exact products by $\sqrt{P}$ and $b$ with their low terms, and
`Fast2Sum` of the two products give $M$ with a low word at most $17.04u$ of the
high word. At $1/z$, $t = 2M/k$ uses `Multiplier::double_divide` with $k$'s
error; $t$ is within a relative $2^{-72.3}$ and $|t_{l}| \le 24.05ut$. Since
$M \ge b$, $t \ge 2^{-480}$.

**Real part.** `Reduction::ln_1p_pair` (`log_reduction.md`) evaluates
$\ln(1 + t + t_{l})$: for $t > 2^{-20}$, `Fast2Sum` on the larger of $1$ and
$t$ gives $1 + t = s + g$ exactly and $l = \operatorname{RN}(g + t_{l})$,
within $u(u + 24.05u)s$ of $1 + t + t_{l}$ ($|l| \le 25.1us$), and
`Reduction::evaluate_sum` (`log.md`) gives $\ln(s + l) = H + T$ as in
`logarithm/complex.md` away from 1, with $t$'s relative error joining the
logarithm's. For $t \le 2^{-20}$, the cubic series
$t + t_{l} - t^2(1/2 - t/3)$ of `logarithm/complex.md` near 1 applies with
$|t_{l}| \le 24.1ut$ ($t^2$ is normal). The logarithmic part is the rounded
value halved.

**Angle.** `Bearing::inside` with the low word (`arctangent.md`) takes
$\operatorname{atan2}(a, \sqrt{Q})$, or $\operatorname{atan2}(b, \pm\sqrt{P})$ with
the sign of $x$ ($\pi - \Theta$ for a negative one), the root renormalized by
Fast2Sum so that $|r_{l}| \le u|r|$: $|t_{l}| \le 3.03ut$ and the quotient is
within $8.5u^2t$, as in `complex_area_tangent.md`, and $\varepsilon_{r}$ adds to the
relative error. The arguments are in $[2^{-500}, 2^{500})$: the larger root is
at most $H \le (1 + |z|)^2$ (times $|z|^2$ at $1/z$), so both roots lie in
$[2^{-482}, 2^{242}]$.

Both parts are normal: $\ln(1 + t)/2 \ge 2^{-482}$, and each angle is at least
the arctangent of a ratio above $2^{-482}$.

## Bounds

The relative errors before the last rounding (`complex_area_sine_window.py`):

| | logarithm, $\ln(s + l)$ | logarithm, series | angle |
|---|---|---|---|
| `Fma`, $z$ | $\le 0.00706u$ | $\le 0.00199u$ | $\le 0.00268u$ |
| `Fma`, $1/z$ | $\le 0.00719u$ | $\le 0.00201u$ | $\le 0.00268u$ |
| `Dekker`, $z$ | $\le 0.00707u$ | $\le 0.00199u$ | $\le 0.00297u$ |
| `Dekker`, $1/z$ | $\le 0.00719u$ | $\le 0.00201u$ | $\le 0.00297u$ |

By the binade argument of `quotient.md` the angle is within
$0.5 + 2^{53}\delta \le 0.5 + 2^{-8}$ ULP and the logarithmic part within
$0.5 + 2^{53}\delta \le 0.5 + 2^{-7}$ ULP.

## Binary32

The components are widened exactly, and $a^2$, $b^2$, and $ab$ are exact in
binary64 (at most 48 significant bits, in $[2^{-298}, 2^{256}]$). At $1/z$,
$a, b < 2^{124}$ keeps $n = a^2 + b^2 < 2^{249}$, so no quantity below
overflows, and every one is normal: $a^2b^2 \ge 2^{-596}$, $X \le H < 2^{498}$,
the roots are at least $ab/\sqrt{X} \ge 2^{-547}$, and $M \ge b$
(`complex_area_sine.md`). Each
quantity is one binary64 word; `complex_area_sine_window.py` certifies the
sums below.

**$E$.** At $z$, $\hat E = \operatorname{RN}(\operatorname{RN}(1 - a^2) + b^2)$.
For $a \in [1/2, 2]$, $a^2$ is a multiple of $2^{-48}$ with $|1 - a^2| \le 3$,
so $1 - a^2$ is exact. For $a < 1/2$, $H \ge E \ge 3/4$ and the rounding of
$1 - a^2$ is at most $u \le (4/3)uH$; for $a > 2$, it is at most
$u(a^2 - 1) \le u(|z|^2 - 1) \le uH$. With the last rounding,
$|\hat E - E| \le \eta H$, $\eta = (7/3)u/(1 - u)$.

At $1/z$, $\tilde E = |z|^4 - a^2 + b^2 = T_{1} + T_{2}$ with
$T_{1} = a^2(a^2 - 1)$ and $T_{2} = b^2(2a^2 + b^2 + 1) \ge 0$; the kernel forms
$\hat T_{1} = \operatorname{RN}(a^2\operatorname{RN}(a^2 - 1))$ (within
$(2u + u^2)|T_{1}|$), $\hat T_{2} = \operatorname{RN}(b^2\operatorname{RN}(\operatorname{RN}(2a^2 + 1) + b^2))$
(within $\gamma_{3}T_{2}$, $\gamma_{3} = (1 + u)^3 - 1$), and
$\hat E = \operatorname{RN}(\hat T_{1} + \hat T_{2})$. For $a \ge 1$ both terms are
nonnegative and $|T_{1}| + |T_{2}| = \tilde E \le \tilde H$. For $a < 1$,
$\tilde H = |z|^2|1 - z^2| \ge a^2(1 - a^2 + b^2) \ge |T_{1}|$, and
$|T_{2}| \le |\tilde E| + |T_{1}| \le 2\tilde H$. So
$|\hat E - \tilde E| \le \eta\tilde H$ with
$\eta = (2u + u^2 + 2\gamma_{3} + u)/(1 - u) \le 9.01u$.

**Roots.** The kernel forms $G = \operatorname{RN}(\hat E^2 + 4\operatorname{RN}((ab)^2))$
(`Dekker` rounds $\hat E^2$ first), $\hat H = \operatorname{RN}(\sqrt{G})$,
$\hat X = \operatorname{RN}(\hat H + |\hat E|)/2$, the root
$\operatorname{RN}(\sqrt{\hat X})$ of the larger root $X = (H + |E|)/2 \ge H/2$,
and $\operatorname{RN}(ab/\operatorname{RN}(\sqrt{\hat X}))$ for the smaller.
$|\hat E^2 - E^2| \le \eta(2 + \eta)H^2$, and an underflow of $\hat E^2$ moves $G$
by at most $2^{-1075}$ against $H^2 \ge 4a^2b^2 \ge 2^{-594}$. The errors of $H$
and $E$ move $\hat H + |\hat E|$ by at most $(\varepsilon_{H} + \eta)H$, a
relative $2(\varepsilon_{H} + \eta)$ of $2X$. Both roots are then within a
relative $\varepsilon_{r}$.

**Parts.** $\hat M = \operatorname{RN}(b\operatorname{RN}(b + \sqrt{\hat Q}) + \operatorname{RN}(\sqrt{\hat P}\operatorname{RN}(\sqrt{\hat P} + a)))$
(`Dekker` rounds the first product), every term nonnegative, so $\hat M$ is
within $(1 + \varepsilon_{r})^2(1 + u)^3 - 1$; $\hat t = 2\hat M$, or at $1/z$
$\operatorname{RN}(2\hat M \cdot \operatorname{RN}(1/\operatorname{RN}(n_{h}^2)))$
with $n_{h} = \operatorname{RN}(a^2 + b^2)$, within a further
$(1 + u)^2/(1 - \gamma_{3})$.

The logarithmic part is $\operatorname{RN}(\ln(1 + \hat t))/2$ by
`Reduction::ln_1p32` (`log.md`, binary32 `ln_1p`): $1 + t \le 2^{261}$ at $z$,
and $1 + t \le 4|1/z|^2(1 + 2^{-20}) \le 2^{300.01}$ at $1/z$, so $|k| \le 302$,
where the bounds of `log.md` hold (their error sums are affine in $k$ and
their ratio to $|k|\ln 2 - \max|\ln z|$ is monotone).

The angle is `Bearing::inside32` (`arctangent.md`, binary32) of
$(\sqrt{\hat Q}, a)$, or of $(\operatorname{sign}(x)\sqrt{\hat P}, b)$; the
quotient of the smaller magnitude by the larger is at least
$2^{-547}/2^{128}$, normal. A relative error $\varepsilon$ in $t$ or in the
root moves the part by at most $\varepsilon/(1 - \varepsilon)$ of it
(`complex_area_sine.md`, Formulas).

The relative errors before the narrowing (`complex_area_sine_window.py`):

| | $\eta$ | roots | $t$ | logarithmic part | angle |
|---|---|---|---|---|---|
| `Fma`, $z$ | $2.34u$ | $2^{-49.80}$ | $2^{-48.58}$ | $2^{-42.43}$ | $2^{-44.69}$ |
| `Fma`, $1/z$ | $9.01u$ | $2^{-48.50}$ | $2^{-47.27}$ | $2^{-42.40}$ | $2^{-44.63}$ |
| `Dekker`, $z$ | $2.34u$ | $2^{-49.72}$ | $2^{-48.51}$ | $2^{-42.43}$ | $2^{-44.69}$ |
| `Dekker`, $1/z$ | $9.01u$ | $2^{-48.47}$ | $2^{-47.24}$ | $2^{-42.40}$ | $2^{-44.63}$ |

Narrowing a binary64 value within a relative $\delta$ gives at most
$0.5 + 2^{24}\delta$ binary32 ULP, also for subnormal results (`product.md`):
$0.5 + 2^{-18}$ for the logarithmic part and $0.5 + 2^{-20}$ for the angle.
