# Complex polygamma functions of orders $n \ge 3$

Errors are in ulps of the exact value per component (`multiplier.md` notation,
$u = 2^{-53}$, $u_{32} = 2^{-24}$), for both multipliers; subnormal bounds are
in ulps of the subnormal grid. Off the real axis both components of
$\psi^{(n)}(z)$ cancel on phase curves, so the bounds are mixed (`docs/BOUNDS.md`).
For $z = x + iy$ ($y > 0$), $s = n + 1 \ge 4$, $R_{n} = 9 + \tfrac{11}{32}s$,
and $M = \max\bigl(0, \lceil\sqrt{\max(0, R_{n}^2 - y^2)} - x\rceil\bigr)$:

$$
S_{n}(x + iy) = |\psi^{(n)}(z + M)| + n!\sum_{k = 0}^{M - 1}|z + k|^{-s} \quad (x \ge 1/2),
$$

and for $x < 1/2$ (with $r = \operatorname{round}(x)$ and $g = x - r \in [-1/2, 1/2]$),

$$
S_{n}(x + iy) = S_{n}(1 - x + iy) + |T_{n}(z)| \quad (y \ge \tfrac{1}{8}n + 9),
$$

$$
S_{n}(x + iy) = S_{n}(1 - x + iy) + n!|g + iy|^{-s} + S_{n}(1 + g + iy) + S_{n}(1 - g + iy) \quad (0 < y < \tfrac{1}{8}n + 9).
$$

This file proves `complex_polygamma_higher.rs`; `complex_polygamma_higher_wide.md`,
`complex_polygamma_higher_cold.md`, `complex_polygamma_fourier.md`, and
`complex_polygamma_overflow.md` prove the companion kernels, and
`complex_polygamma_higher.py` certifies the constants, truncation remainders,
conditioning bounds, and error sums.

| Scope ($n \ge 3$) | binary64 | binary64 subnormal | binary32 |
|---|---|---|---|
| real axis ($y = \pm 0$) | `polygamma_higher.md` | `polygamma_higher.md` | `polygamma_higher.md` |
| off the real axis | $\le 0.5$ ULP $+ 2^{-3}$ ULP($S_{n}$) | $\le 0.75$ ULP $+ 2^{-4}$ ULP($S_{n}$) | $\le 0.5$ ULP $+ 2^{-6}$ ULP($S_{n}$) |
| $x=1/2$, $\vert y\vert\ge n/8+9$, real component (odd $n$) or imaginary component (even $n$) | $\le 0.5 + 2^{-5}$ ULP | same | $\le 0.5 + 2^{-28}$ ULP |

For $n \ge 16384$ off the real axis where a right-half-plane evaluation $w$
falls in the oscillatory super-overflow wedge $\tfrac{1}{2}\sqrt{s} < |w| < R_{n}$
(where $S_{n}(w) > 2^{1130} \gg \Omega$), the direct right-half-plane kernel
covers the near-real strip and certified signed overflows via direct Hurwitz
sums, Euler–Maclaurin, sixteenth-order steep-angle differences, and near-resonant
quadrature (`complex_polygamma_overflow.md`). The reflected tests combine pole
and Fourier windows (`complex_polygamma_fourier.md`). Unresolved coordinates
near zero curves inside super-overflow return NaN. On the upper Fourier
half-line the reflection coordinate is evaluated independently.

## Symmetries and special values

Both formats evaluate at $(x, y) = (\operatorname{Re} z, |\operatorname{Im} z|)$
and restore the sign of $\operatorname{Im} z$ on exit, so
$\psi^{(n)}(\bar z) = \overline{\psi^{(n)}(z)}$ holds bit for bit.

- **NaN and real axis:** Any NaN component returns $(\mathrm{NaN}, \mathrm{NaN})$.
  At $y = \pm 0$, the real higher-order `polygamma` runs on $x$, with imaginary
  part $\pm 0$ signed as $\operatorname{Im} z$ (or NaN when the real value is NaN).
- **Infinite components off the axis ($y > 0$):** At $x = -\infty$, $T_{n}(z)$
  has no limit and returns $(\mathrm{NaN}, \mathrm{NaN})$. For $x = +\infty$,
  $\psi^{(n)}(z) \to (+0, -0)$ for odd $n$ and $(-0, +0)$ for even $n$. For
  finite $x$ and $y = +\infty$, let $a = x - 1/2$. The first two terms of the
  Euler–Maclaurin expansion give
  $-\Gamma(n)i^{n}y^{-n}(1 + ina/y + O(y^{-2}))$. The signed limits are
  $(-0, -\operatorname{copysign}(0, a))$, $(\operatorname{copysign}(0, a), -0)$,
  $(+0, \operatorname{copysign}(0, a))$, and $(-\operatorname{copysign}(0, a), +0)$
  for $n \equiv 0, 1, 2, 3 \pmod 4$. At $a = 0$, reflection gives half of
  $T_{n}(1/2 + iy)$ in the smaller component. Its leading Fourier term is
  $-(2\pi)^{s}i^{s}e^{-2\pi y}$, giving the same signs as $a = +0$.

## Fast path ($3 \le n \le 35$, $2^{-60} \le y < 64$, $-64 < x < 64$)

Away from the pole neighborhoods ($x \ge 1/2$, or $y \ge 2^{-24}$, or
$|g| \ge 2^{-24}$), evaluation divides into three strips:

- **Right half-plane ($x \ge 1/2$, `positive_fast`):** Batch-inverts the real
  squared moduli $|z + k|^2$ up to the squared tabulated binary64 cutoff
  ($M \le 31$) with a single hardware division. If the fused entry test and
  the batch test differ at the cutoff, the batch can contain only the endpoint
  ($M = 0$), whose preceding prefix product is the empty product $1$. Dominant
  shifts run in complex double words, while suppressed shifts
  ($|z + k|^2 \ge 16|z|^2$ for $s \ge 7$, $64|z|^2$ for $s < 7$, so
  $|z + k|^{-s} \le 2^{-14}|z|^{-s}$) run in single-word binary64. At
  $w = z + M$, `complex_em15` evaluates the 15-term Euler–Maclaurin polynomial
  in $t = w^{-2}$ with `POLYGAMMA_HIGHER_EM`, as in `polygamma_higher.md`.
- **Central strip ($-1/2 < x < 1/2$, `shifted_fast`):** Evaluates
  $\psi^{(n)}(1 + z)$ via `positive_fast` and adds
  $(-1)^{n + 1}n!\thinspace z^{-s}$.
- **Left half-plane ($x \le -1/2$, `ReflectionFastComplex`):** Combines
  $(-1)^{n}\overline{\psi^{(n)}(1 - x + iy)}$ with $T_{n}(g + iy)$:
  - For $y \ge 2.5 + 0.08 n$ (`q_term_fast`), evaluates the 3-term Fourier
    expansion $(2\pi)^{s}i^{s}(q + 2^{n}q^2 + 3^{n}q^3)$
    ($q = e^{-2\pi y + 2\pi ig}$), where $|2^{n}q| \le 2^{-13}$ (no zeros on
    $y \ge 2.5 + 0.08 n$) and the $k \ge 4$ tail is below $2^{-68.5}$ relative
    to $k = 1$.
  - For $2^{-60} \le y < 2.5 + 0.08 n$ (`split_term_fast`), evaluates the
    right-half-plane split across $1 \pm g \in [1/2, 3/2]$:

    $$
    T_{n}(g + iy) = (-1)^{n + 1}n!(g + iy)^{-s} + \psi^{(n)}(1 + g + iy) + (-1)^{n + 1}\overline{\psi^{(n)}(1 - g + iy)}.
    $$

At $g = 0$ and $|g| = 1/2$, symmetry collapses the two right-half-plane calls
into a single `positive_fast` evaluation at $1 + iy$ or $3/2 + iy$ and enforces
the exact zero component of $T_{n}$. The half-integer formula always uses
$g = +1/2$ by the unit periodicity of $T_{n}$.

### Complex polynomial error

The squared cutoff is exact. Rounding in the squared modulus and in the
high word of the shifted coordinate is covered by the radial margin
$2^{-44}$ from `polygamma_higher.md`. Let $J$ be the degree in $t = w^{-2}$.
Euler–Maclaurin through $J + 1$ bounds the absolute bracket error of
truncation at $J$ by

$$
|c_{J+1}||w|^{-2J-2}\left(1 + \frac{(n+2J+2)\pi}{2|w|}\right).
$$

The first term is the omitted polynomial term. For the integral remainder
use the bound $|B_{2J+2}|$ on the periodic Bernoulli factor and
$|w+v|^{2} \ge |w|^{2}+v^{2}$ for $v \ge 0$. After scaling by $|w|$ the
integral is bounded by $\int_{0}^{\infty}(1+v^{2})^{-1}dv = \pi/2$.
The certificate bounds the resulting bracket error by $2^{-60}$ for
$J = 15$ and $2^{-33}$ for $J = 10$ over the full respective radial domains.
Since $\operatorname{Re}(1 + n/(2w)) \ge 1$, the coefficient envelopes and
remainders give lower bounds $7/8$ and $3/4$ on the exact bracket magnitudes.

The single-word tail for $J = 15$ uses complex Horner steps. The norm
error of a step is at most $6u(|t||h| + |c_{j}|)$ for incoming value $h$;
it follows by bounding each of the two products and two sums in each
component and taking the Euclidean norm. The rounded $t$ and coefficient
add at most one relative $u$ each in norm. A term traverses at most twelve
such steps before the double-word Horner steps propagate its error, giving
the absolute tail allowance $128u\sum_{j \ge 4}|c_{j}t^{j}|$. The
double-word square, products and compensated sums contribute at most
$256u^2$ of absolute bracket error. Adding truncation and dividing by $7/8$
gives the binary64 relative error of the tail bracket.

### Conversion to the mixed magnitude

The fast evaluation can stop at a different shift from the one defining
$S_{n}$. Write $H(w) = (n-1)!|w|^{-n}$ and let $B(w)$ be the exact bracket,
so $|\psi^{(n)}(w)| = H(w)|B(w)|$. At the published radius $R_{n}$ and
beyond, the coefficient and remainder envelopes give $|B(w)| > 3/4$.
If the fast path stops before the published shift, the triangle inequality
bounds its tail magnitude by $S_{n}$. If it stops at or after it, $H$ is
decreasing along the shifts and the published tail is at least $3H/4$ at
its endpoint. In either case, the multiplier of an absolute fast bracket
error is at most $4S_{n}/3$, using the fast bracket lower bounds when the
fast path stops first.

For a right-half-plane point $w$ of modulus $r$, monotonicity and
$|w+k|^{2} \ge r^{2}+k^{2}$ give the envelope

$$
n!\sum_{k\ge0}|w+k|^{-s} \le n! r^{-s}(1+r I_{s}),
\qquad I_{s}=\int_{0}^{\infty}(1+v^{2})^{-s/2}\thinspace dv.
$$

Starting at the published endpoint, the certificate bounds this envelope
by $13$ times its exact tail magnitude. The shifts before it are already
included in $S_{n}$, so the fast shift sum of magnitudes is at most
$13S_{n}$. Including the fast endpoint, where $|B(w)|<2$, gives a scale
below $16S_{n}$ for the double-word arithmetic. The same estimates apply
to each right-half-plane term in the low central strip and in the
reflected split. Where the fast path uses a Fourier series but $S_{n}$
uses the split, $|T_{n}|$ is bounded by the split magnitudes by the triangle
inequality. The omitted Fourier terms are first bounded relative to the
leading harmonic, then converted to $|T_{n}|$ using the bound $1/256$ on
the sum of the other harmonics relative to the first one.

For $|x|<1/2$ and $y\ge y_{0}=9+n/8$, the kernel shifts to $1+x+iy$ while
$S_{n}$ uses reflection. Here $S_{n}\ge |\psi^{(n)}(1-x+iy)|$. The coefficient
envelope at $y_{0}$ gives a lower bound $L$ on $|B(1-x+iy)|$, with
$|1-x+iy|^{2}\le y^{2}+9/4$. The fast endpoint has modulus at least
$\max(y,R)$, where $R$ is its tabulated radius with the rounding margin.
Consequently its $H$ is bounded by
$(1+9/(4\max(y_{0},R)^{2}))^{n/2}S_{n}/L < 7S_{n}/2$.
The sum of the pole and shifted powers is bounded by
$n!y^{-s}(2+yI_{s})$, and the endpoint magnitude by $2(n-1)!y^{-n}$.
The certificate bounds their combined scale by $64S_{n}$.
There are no suppressed binary64 shifts on this part of the strip: the
initial shifted point has modulus at least $y_{0}$, and every subsequent
shift before the endpoint has modulus less than $4y_{0}$.
