# The first-quadrant kernels over every finite operand

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `WideFaddeeva` | Finite $z = a + ib$, $a, b \ge 0$ | $w(z)$ as two `Wide` values; adds $\le 40u^2 < 2^{-100}$ to fast-kernel errors; dropped terms $< 2^{-75}$ |
| `WideDawson` | Finite $z = a + ib$, $a, b \ge 0$ | $D(z)$ as two `Wide` values with single final rounding (including subnormal/zero/infinity) |
| `WideExponential` | Finite $z = a + ib$, $a, b \ge 0$ | $e^{-z^2}$ as two `Wide` values (saturated for $\vert b^2 - a^2\vert \ge 2800$) |

Hypotheses: `multiplier.md` notation ($u = 2^{-53}$); `Wide` values
(`wide.md`) are double words with a separate exponent: each product
(`M::double_product`, under `Fma` or `Dekker`) is within $3u^2$, each sum within
$2u^2$ of its terms, and the final rounding is the only one. For $z = a + ib$,
$a, b \ge 0$
finite, `WideFaddeeva`, `WideDawson`, and
`WideExponential` return $w(z)$, $D(z)$, and $e^{-z^2}$ as two `Wide`
values; `faddeeva.md` gives the errors of the fast kernels they call, and
`faddeeva.py` checks the constants below.

## $w$

- **Fast domain** ($a = 0$ or $2^{-900} \le a < 2^{20}$, $b < 2^{20}$, and
  $b \ge 2^{-900}$ when $a \ge 26$): `quadrant_band`, its errors.
- **$a \ge 26$, $b < 2^{-900}$**:
  $\operatorname{Re} w = e^{b^2 - a^2}\cos 2ab + \tfrac{1}{\sqrt\pi}R(a, b)$, where
  $\cos 2ab = 1$ within $2^{-1700}$ and $R$ of the far series is $b$ times a
  function of $a$ and $b^2$: `far` at $(a, 2^{200}b)$ gives $R$ within its
  relative error and a further $2^{-1300}$, scaled back exactly by the
  exponent, and $e^{b^2 - a^2}$ comes from `WideExponential`. Both terms are
  positive. $\operatorname{Im} w = \tfrac{1}{\sqrt\pi}J$ from the same call:
  $J$ depends on $b$ only through $b^2 < 2^{-1398}$.
- **$a \ge 2^{20}$ or $b \ge 2^{20}$**: with $1/z = p - iq$ and $v = 1/z^2$,
  $|v| \le 2^{-40}$,

  $$
  w = \frac{1}{\sqrt\pi}\Bigl(q\Bigl(1 + \frac{3p^2 - q^2}{2}\Bigr) + ip\Bigl(1 + \frac{p^2 - 3q^2}{2}\Bigr)\Bigr),
  $$

  the series of `faddeeva_series.md` to $n = 1$: the terms from $n = 2$ on are below
  $\tfrac{3}{4}|v|^2 \le 2^{-80}$ of each component (their real and imaginary
  parts carry the factors $q$ and $p$ as in `far`), and the remainder bounds
  of `faddeeva_series.md` with $N = 2$ are below $2^{-75}$ there. $|z|^2$, $p$, and
  $q$ are `Wide` values from the exact operands; the corrections, below
  $2^{-38}$, are formed from the binary64 values of $p^2$ and $q^2$ within
  $2^{-90}$.

## $D$

Inside the domain of `dawson` (both components below $2^{20}$ and
$b^2 - a^2 < 700$, components zero or from $2^{-900}$ on): `dawson`.
Otherwise $D = -\tfrac{i\sqrt\pi}{2}(w - e^{-z^2})$ with `WideFaddeeva` and
`WideExponential`, $e^{-z^2}$ left out for $b < 1/2$: there $|z| \ge 2^{20}$ and
$|e^{-z^2}| \le e^{1/4 - 2^{40}}$, and `WideFaddeeva` is the asymptotic series of $w$,
which equals $i\kappa$ times that of $D$. Where $e^{-z^2}$ enters, it is at
least $e^{700 - 1/4}$ times larger than $|w| \le 1$, or $|z| \ge 2^{20}$.

## $e^{-z^2}$

$g = b^2 - a^2$ as a double word exact to one rounding of its low word:

- $a = b$: $g = 0$;
- $\max(a, b) \ge 2^{511}$ and $a \ne b$: $|g| \ge 2^{970}$, saturated;
- $a/2 \le b \le 2a$: $b - a$ is exact (Sterbenz), $b + a$ is a double word by
  `TwoSum`, and $g = (b - a)(b + a)$ is its exact product plus
  $(b - a)$ times the low word, rounded once, renormalized by `TwoSum`;
- otherwise $|g| \ge \tfrac{3}{4}\max(a, b)^2$, and the exact squares as in
  `gaussian` (low words below $2^{-42}$ while $|g| < 2800$).

For $|g| < 2800$, $M = e^{g/2}$ by `Power::reduce_sum` at $g/2$
($|g/2| < 1400 < 1419$ keeps $|k| < 2^{18}$) and `Gaussian::product` with 1,
then $e^{-z^2} = M^2(\cos 2ab - i\sin 2ab)$: the relative error of $M^2$ is
twice that of $M$.

For $g \le -2800$ the components are zero, and for $g \ge 2800$ they are
$2^{5000}$ times the cosine and the sine, beyond the range, with their signs:
every product of the cold paths with $e^{-z^2}$ then lies below
$2^{-4039 + 1100}$ or above $2^{4039 - 1100}$, outside the range of binary64.

The phase $2ab$ is reduced with `turns` when
$\lfloor\log_2 a\rfloor + \lfloor\log_2 b\rfloor \ge 15$ (where $E \ge -88$);
below $-960$, $2ab < 2^{-958}$ gives $\cos 2ab = 1$ and $\sin 2ab = 2ab$
(formed in `Wide`) within $2^{-1917}$; in between, $a$ and $b$ are balanced by
a power of two so their exact product lies in Dekker's range and
`Angle::radians_sum` reduces it ($2ab < 2^{18}$).

## Errors

Every `Wide` path adds at most $40u^2 < 2^{-100}$ to the relative errors of
the fast kernels it calls, and its result is rounded once, also to a
subnormal value, zero, or infinity. The terms dropped above are below
$2^{-75}$ of their components.
