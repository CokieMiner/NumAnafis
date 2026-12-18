# Complex Riemann zeta Taylor–Goertzel and strip Horner paths

This file proves the precomputed binary64 Taylor–Goertzel and direct strip
Horner evaluators used by `complex_zeta.md`, for both multipliers (`Fma` and
`Dekker`, $u = 2^{-53}$). Every table word, Cauchy remainder, lower bound, and
hybrid rounding bound is certified in interval arithmetic by `complex_zeta.py`.

| Path | Domain | Scale basis | Certified pre-rounding bound |
|---|---|---|---|
| Core Goertzel (`ZETA_CORE_HI` / `LO`) | $x \in (-1.5, 16.5)$, $0 < y \le 4$ | $\vert G(z)\vert$ | $\le 2^{-60.17}$ |
| Strip Horner (`ZETA_STRIP_HI` / `LO`) | $x \in (-1.5, 1.5]$, $4 < y < 64$ | $S(z)$ | $\le 2^{-58.63}$ |
| Left-half-plane cone (`ZETA_LHP_HI` / `LO`) | $x \in (-64, -1.5]$, $0 < y \le 0.35\vert c\vert$ | $\vert F(z)\vert$ | $\le 2^{-59.52}$ |

Here $G(z) = (z - 1)\zeta(z)$, $F(z) = 2^{z}\pi^{z - 1}\Gamma(1 - z)\zeta(1 - z)$
is the reflection envelope, and $S(z)$ is the component scale of
`complex_zeta.md`.

## Real-coefficient Goertzel recurrence

For a function $f$ holomorphic on a disk centered at $c \in \mathbb{R}$ and
real on the real axis, every Taylor coefficient $a_{k} = f^{(k)}(c)/k!$ is
real. Writing $z - c = \xi + iy$ with real offset $\xi = x - c$, exact
$p = 2\xi$, and double-word $q = \xi^{2} + y^{2}$, the 1-way backward Goertzel
recurrence starts from $b_{D + 1} = b_{D + 2} = 0$ and iterates

$$
b_{k} = p\thinspace b_{k + 1} - q\thinspace b_{k + 2} + a_{k} \qquad (k = D, \dots, 1),
$$

finishing with

$$
R = \xi\thinspace b_{1} - q\thinspace b_{2} + a_{0}, \qquad B = b_{1},
$$

which gives $\sum_{k = 0}^{D} a_{k}(\xi + iy)^{k} = R + iyB$ with $y$ factored
analytically out of the imaginary part.

Upper indices $k \ge k_{\mathrm{dw}}$ run in single-word binary64 arithmetic
and switch to unnormalized double-word arithmetic for $k < k_{\mathrm{dw}}$,
renormalizing once at completion. Because every double-word step splits the
high word exactly via `TwoProduct` (`multiplier.md`) and propagates the low
word linearly, omitting intermediate renormalizations keeps the double-word
rounding error at $O(u^{2})$ while single-word tail rounding is bounded by
$6(D - k_{\mathrm{dw}} + 1)u\sum_{k = k_{\mathrm{dw}}}^{D} |a_{k}|R^{k}$ for
both `Fma` and `Dekker`.

### Core deflated zeta

The entire function $G(z) = (z - 1)\zeta(z)$ has no zeros on
$[-1.5, 16.5] \times [0, 4]$ (`complex_zeta.py` certifies $|G(z)| > 0.04$ via
interval subdivision). Eighteen integer centers $c_{j} = j - 1$
($j = 0, \dots, 17$) give an exact offset $\xi = x - c_{j}$ by Sterbenz's lemma
and select $(D, k_{\mathrm{dw}})$ from $r^{2} = \xi^{2} + y^{2}$ across six
radius bands $R \le 0.0625, 0.25, 0.5, 1.12, 2.07, 4.03$:
$D \in \lbrace 9, 12, 15, 21, 27, 37\rbrace$ and
$k_{\mathrm{dw}} \in \lbrace 3, 4, 5, 8, 11, 18\rbrace$.

### Left-half-plane log-envelope

On $\operatorname{Re} z < 0$, $F(z)$ is analytic and zero-free, so $\ln F(z)$
is holomorphic on $|z - c| < |c|$. Twenty-two binade centers (4 uniform centers
per binade on $(-64, -1.5]$, giving exact $\xi = x - c$ by Sterbenz's lemma)
evaluate $\ln F(z) = \lambda + i\theta$ over four cone bands
$y \le 0.05|c|, 0.15|c|, 0.25|c|, 0.35|c|$ with
$D \in \lbrace 18, 23, 30, 38\rbrace$ and
$k_{\mathrm{dw}} \in \lbrace 5, 6, 8, 10\rbrace$, then multiply
$e^{\lambda + i\theta}$ by $\sin(\pi z/2)$.

## Direct critical-strip complex Horner

On $(-1.5, 1.5] \times (4, 64)$, $\zeta(z)$ is holomorphic around all 30
imaginary-axis centers $z_{j} = i(5 + 2j)$ ($j = 0, \dots, 29$); the simple pole
at $z = 1$ lies at distance $\sqrt{1 + (5 + 2j)^{2}} \ge \sqrt{26}$. With
$w = x + i(y - y_{j})$ (both components exact: $x$ unchanged and $y - y_{j}$
exact by Sterbenz's lemma, $|x| \le 1.5$, $|y - y_{j}| \le 1$), four radius
bands ($R \le 0.5, 0.8, 1.1, \sqrt{3.25}$) split the polynomial at index
$2m_{\mathrm{dw}}$:

1. Upper degrees $2m_{\mathrm{dw}} \dots D$ evaluate the even and odd parts
   $E(w^{2})$ and $O(w^{2})$ in single-word complex Horner on $w^{2}$, then
   combine once as $E + wO$.
2. Lower degrees $0 \dots 2m_{\mathrm{dw}} - 1$ finish via 1-way unnormalized
   double-word complex Horner with exact single-word components $(x, y - y_{j})$.

Evaluating $\zeta(z)$ directly removes pole division across the strip. The
single-word upper tail error is bounded by
$8(D - k_{\mathrm{dw}} + 1)u\sum_{k = k_{\mathrm{dw}}}^{D} |a_{k}|R^{k}$ for
both `Fma` and `Dekker`.

## Pole division, subnormals, and quarter rotation

- **Factored pole division:** Writing $a + a_{l} = \text{TwoSum}(x, -1)$ and
  $G(z) = R + iyB$, dividing by $z - 1 = a + iy$ takes the form

$$
\zeta(z) = \frac{Ra + y^{2}B}{a^{2} + y^{2}} + i\thinspace y\thinspace\frac{Ba - R}{a^{2} + y^{2}}.
$$

  Keeping $y$ outside the imaginary quotient until the final product (carried
  in `Wide` when $y < 2^{-400}$) preserves full precision down to subnormal
  $y = 2^{-1074}$ without underflow.
- **Immediate pole neighborhood ($|a| + y < 2^{-400}$):** At $c_{2} = 1$,
  $a_{0} = 1$ is exact, so
  $\zeta(z) = 1/(a + iy) + a_{1} + a_{2}w + O(2^{-800})$. Forming $1/(a + iy)$
  via `ComplexQuotient::reciprocal` (`quotient.md`) and adding $a_{1}$ and
  $ya_{2}$ preserves $\operatorname{Re}\zeta(1 + iy) = \gamma + O(y^{2})$ down
  to $y = 2^{-1074}$.
- **Exact quarter-turn sine product:** Writing $x/2 = k + g$ with
  $k \in \mathbb{Z}$ and $|g| \le 1/2$, the factor
  $\sin(\pi z/2) = (-1)^{k}\sin(\pi(g + iy/2))$ is computed via
  `ComplexGamma::sine` (`complex_gamma.md`). At $g = 0$ (where
  $\sin(\pi iy/2) = i\sinh(\pi y/2)$ is purely imaginary) and at $|g| = 1/2$
  (where $\sin(\pi(\pm 1/2 + iy/2)) = \pm\cosh(\pi y/2)$ is purely real), the
  phase is rotated by an exact quarter turn rather than rounded, eliminating
  phase drift at negative integers.

## Certification

`complex_zeta.py` computes exact Taylor series to degree 74 (left-half-plane
and strip) and 84 (core), bounds every remaining tail on Cauchy circles of
radius $10$ (core), $0.85|c|$ (left-half-plane cone), and $4.5$ or $6$ (strip),
certifies 2D interval lower bounds on $|G(z)|$ and $S(z)$ (including $|\chi(z)|$
on $x \in [-1.5, -0.5]$), and sums truncation, coefficient rounding, and
single/double-word evaluation errors to verify the headline table under both
`Fma` and `Dekker`.
