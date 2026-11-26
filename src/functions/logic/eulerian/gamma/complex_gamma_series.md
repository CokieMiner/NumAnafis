# Complex log-gamma: Stirling's series, recurrence, and reflection sine

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ComplexGamma::modulus` | Double-word $w = a + a_{l} + i(y + y_{l})$, normal range | $M + M_{l} = \vert w\vert^2$ within $4u^2 M$ (`Fma`) or $6u^2 M$ (`Dekker`) |
| `ComplexGamma::stirling`, `correction_with` | $a \ge 8$ or ($a \ge 1/2$ and $y \ge 10$) | $\vert R_{12}(w)\vert \le 2^{-59.51}$ ($\le 2^{-63.7}$ on $a \ge 8$); `correction_with` error $< 2^{-59.4}$ |
| `ComplexGamma::right`, `separate` | $1/2 \le x < 8$, $2^{-400} \le y < 10$ | $\sum_{k < n}\ln(z + k) = \operatorname{Log} P + 2\pi i\cdot\text{turns}$ (`right`, $n \le 8$) or direct sum (`separate`) |
| `ComplexGamma::trigonometric`, `sine` | $\vert g\vert \le 1/2$, $\vert g_{l}\vert \le 2^{-44}$, $y \ge 2^{-400}$ | Double-word $\ln\sin\pi(g + g_{l} + i(y + y_{l}))$ with sign flag and angle in $(-\pi/2, \pi/2]$ |

This file proves the double-word building blocks of `complex_gamma_series.rs`,
used by `complex_gamma.rs` (`complex_gamma.md`) and `complex_beta.rs`
(`complex_beta.md`). Notation follows `multiplier.md` ($u = 2^{-53}$), and
`complex_gamma.py` certifies the Stieltjes bounds, thresholds, and error sums
for both `Fma` and `Dekker`.

## Stirling's series and Stieltjes remainder

For $w = a + a_{l} + i(y + y_{l})$ in the right half plane with either
$a \ge 8$ (`STIRLING`) or $a \ge 1/2$ and $y \ge 10$ (`STIRLING_ACROSS`),

$$
\ln\Gamma(w) = \bigl(w - \tfrac{1}{2}\bigr)\ln w - w + \ln\sqrt{2\pi} + \mu(w),
\qquad \mu(w) = \sum_{k = 0}^{11} c_{k}w^{-2k - 1} + R_{12}(w),
$$

with $c_{k} = B_{2k + 2}/((2k + 2)(2k + 1))$ (`GAMMA_STIRLING`). By Stieltjes's
bound on Binet's integral (DLMF 5.9.10, 5.11.ii), for $\operatorname{Re} w > 0$,

$$
|R_{12}(w)| \le |c_{12}|\thinspace |w|^{-25}\sec^{26}\bigl(\tfrac{1}{2}\arg w\bigr),
\qquad \sec^2\bigl(\tfrac{1}{2}\arg w\bigr) = \frac{2|w|}{|w| + \operatorname{Re} w}.
$$

Since $|w|^{-25}\sec^{26}(\tfrac{1}{2}\arg w)$ decreases along rays and as
$\operatorname{Re} w$ increases, its maximum on $\lbrace a \ge 8, y \ge 0\rbrace \cup \lbrace a \ge 1/2, y \ge 10\rbrace$
lies on the boundary segments $\lbrace 8\rbrace \times [0, \infty)$ and
$\lbrace 1/2\rbrace \times [10, \infty)$. `complex_gamma.py` covers both segments up to
$y = 64$ with $512$ outward-rounded balls and bounds $|w| \ge 64$ using
$\sec^2(\tfrac{1}{2}\arg w) < 2$:

$$
|R_{12}(w)| \le 2^{-59.51}, \qquad |w|\thinspace|R_{12}(w)| \le 2^{-56.15},
$$

and on $a \ge 8$ alone, $|R_{12}(w)| \le 2^{-63.7}$. Beyond
$\max(|a|, y) \ge 2^{400}$ (`LARGE`), $|\mu(w)| < \tfrac{1}{12}\cdot 2^{-400} < 2^{-403}$
is omitted in `correction`.

- **Modulus and reciprocal.** `ComplexGamma::modulus` forms
  $M + M_{l} = (a + a_{l})^2 + (y + y_{l})^2$ from two `two_product`s, sorted
  `Fast2Sum` of the squares, and $2(aa_{l} + yy_{l})$, normalized by `Fast2Sum`
  within $4u^2 M$ (`Fma`) or $6u^2 M$ (`Dekker`). Both `stirling` and
  `correction_with` share $(M, M_{l})$ and `Multiplier::double_reciprocal`
  (`multiplier.md`), which approximates $1/(M + M_{l})$ within $9.1u^2/M$ so
  `double_product` and `scale_double` give $\operatorname{Re}(1/w)$ and
  $\operatorname{Im}(1/w)$ to double-word precision.
- **Estrin tail and $c_{0}/w$ head.** In `correction_with`, $c_{0}/w$ is
  evaluated in double words while $w^{-3}\sum_{k = 1}^{11} c_{k}w^{-2(k - 1)}$
  is evaluated in single words by four-term Estrin blocks (`real_block4`) using
  `M::complex_square`, `M::complex_mul_add`, and `M::complex_product`. Since
  $|w| \ge 8$, $|w|^{-3}|c_{1}| < 2^{-17.1}$, so single-word roundings on the
  cubic tail stay below $2^{-65}$, and `correction_with` has total error below
  $2^{-59.4}$ (`complex_gamma.py`).
- **Principal logarithm and product.** $\ln|w| = \tfrac{1}{2}\ln(M + M_{l})$
  uses `Reduction::extended_sum` (`pow.md`, relative error $\le 2^{-68.36}$),
  and $\arg(a + a_{l} + i(y + y_{l}))$ uses `Bearing::extended(y, a)`
  (`arctangent.md`, absolute error $\le 2^{-71.70}$) plus the linear low-word
  correction $(ay_{l} - ya_{l})/M$ (exact up to $O(u^2)$). The products of
  $(a - \tfrac{1}{2} + a_{l}) + i(y + y_{l})$ with $\ln|w| + i\arg w$ and the
  subtraction of $w - \ln\sqrt{2\pi}$ use `two_product` and TwoSum.

## Upward recurrence

For $1/2 \le x < 8$ and $2^{-400} \le y < 10$, let $n = \lceil 8 - x\rceil \in \lbrace 1, \dots, 8\rbrace$
and $P = \prod_{k = 0}^{n - 1}(z + k)$.

- **Branch tracking (`right`).** Each factor $z + k$ lies in the open first
  quadrant ($\arg(z + k) \in (0, \pi/2)$), so $\sum_{k = 0}^{n - 1}\arg(z + k) \in (0, 4\pi)$
  advances monotonically and crosses the negative real axis ($\arg = \pi$ or
  $3\pi$, where $\operatorname{Im}$ changes sign from $\ge 0$ to $< 0$) at most
  twice. Counting transitions `imaginary >= 0 && next < 0` in `turns` recovers
  the exact sheet count $k \in \lbrace 0, 1, 2\rbrace$ such that
  $\sum_{k < n}\ln(z + k) = \operatorname{Log} P + 2\pi i\cdot\text{turns}$,
  requiring only **one** logarithm (`ComplexGamma::logarithm`) after at most
  $7$ double-word complex multiplications (each within $10u^2$ `Fma` or $16u^2$
  `Dekker`).
- **Range fallback (`separate`).** `ComplexGamma::logarithm` requires both
  components of $P$ to lie in $[2^{-500}, 2^{500})$ (so squares neither
  underflow nor overflow and `Bearing::extended` applies). When a component of
  $P$ falls below $2^{-500}$ (near a curve where $\operatorname{Re} P = 0$ or
  $\operatorname{Im} P = 0$), `right` returns `None` and the cold path calls
  `separate`, which sums $\operatorname{Log}(z + k)$ directly over $k < n$
  (where $x + k \in [1/2, 8)$ and $y \in [2^{-400}, 10)$ both lie strictly inside
  $[2^{-500}, 2^{500})$, with `turns = 0`).

## Reflection logarithm

For $|g| \le 1/2$, $|g_{l}| \le 2^{-44}$, and $y \ge 2^{-400}$, write
$\zeta = \pi(g + g_{l}) + i\pi(y + y_{l})$:

- **$y \ge 12$ (`SINE_ACROSS`):** Since $\sin\zeta = \frac{i}{2}e^{-i\zeta}(1 - e^{2i\zeta})$
  with $|e^{2i\zeta}| = e^{-2\pi(y + y_{l})} \le e^{-24\pi} < 2^{-108.7}$, the
  principal branch on $y > 0$, $|g| \le 1/2$ satisfies

  $$
  \ln\sin\zeta = \pi(y + y_{l}) - \ln 2 + i\pi\bigl(\tfrac{1}{2} - g - g_{l}\bigr) + O(e^{-2\pi y}),
  $$

  with $|-\ln(1 - e^{2i\zeta})| < 2^{-108.7}$ (`complex_gamma.py`), evaluated
  from `Tables::PI` and `Tables::LN_2` in double words.
- **$2^{-400} \le y < 12$:** $\sin\zeta = \sin\alpha\cosh\beta + i\cos\alpha\sinh\beta$
  for $\alpha = \pi(g + g_{l})$ and $\beta = \pi(y + y_{l}) < 38$.
  `trigonometric` evaluates $\sin\alpha$, $\cos\alpha$ via `Angle::half_turns`
  and `Angle::sine_cosine_double` (`half_turns.md`, within $2^{-72}$ relative per
  component; with linear $\pi g_{l}$ correction when `LOW` is set) and
  $\sinh\beta$, $\cosh\beta$ via `HyperbolicPair::binary64` (`sinh.md`,
  within $0.0001472u$), exact-scaled by $2^{\text{exponent}}$ ($\beta < 38 \implies 2^{\text{exponent}} \le 2^{55}$).

  Then $|\sin\zeta|^2 = \sin^2\alpha + \sinh^2\beta \ge \sinh^2(\pi\cdot 2^{-400}) > 2^{-800}$
  enters `Reduction::extended_sum` for $\operatorname{Re}\ln\sin\zeta$. When
  $\sin\alpha < 0$, `sine` factors out $-1$ (returning `SIGN`, which flips the
  sign of $\Gamma$ and subtracts $\pi$ from the integer-turn count of
  $\ln\Gamma$) so the real argument $|\sin\alpha|\cosh\beta$ of
  `Bearing::extended` is nonnegative and the returned angle stays in
  $(-\pi/2, \pi/2]$ without adding $\pi$ across a tiny imaginary part.
