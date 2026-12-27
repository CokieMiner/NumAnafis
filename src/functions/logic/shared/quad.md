# 256-bit floating-point arithmetic (`Quad`)

`Quad` represents a normalized 256-bit binary floating-point value with an
independent `i64` exponent, used on cold root-cancellation paths
(`polygamma_reflection.md`).

| Operation | Hypotheses | Guarantee |
|---|---|---|
| `from_u64`, `from_i64`, `from_f64`, `from_parts` | finite binary64, integer, or normalized words | exact |
| `negated`, `abs`, `scale`, `unit_fraction` | any `Quad` | exact |
| `bernoulli_over_fac` | index $1 \le j \le 25$ | 256-bit tangent-number table of $\vert B_{2j}\vert/(2j)!$ |
| `add` | any two `Quad` values | error $< 2^{-319}\max(\vert a\vert, \vert b\vert) + 2^{-255}\vert a + b\vert$ |
| `mul` | any two `Quad` values | relative error $< 2^{-255}$ |
| `recip` | nonzero `Quad` | relative error $< 2^{-250}$ |
| `sqrt` | nonnegative `Quad` | relative error $< 2^{-249}$ |
| `exp` | $\vert v\vert \le 10^{9}$ | relative error $< 2^{-250} + \vert v\vert\cdot 2^{-253}$ |
| `ln` | $v > 0$ | absolute error $< 2^{-250}$ |
| `sin_cos_pi`, `sin_cos_rad` | $\vert v\vert < 2^{50}$ / $\vert v\vert < 2^{48}$ | component error $< 2^{-250}$ |
| `lgamma_pos`, `digamma_pos` | $z > 0$ | relative error $< 2^{-244}$ |
| `rgamma` | finite $z$ | relative error $< 2^{-240}$ |
| `to_wide` | any `Quad` | relative error $< 2^{-105}$ |
| `round` | any `Quad` | correctly rounded binary64 (ties to even), including subnormals |

## Representation

A nonzero `Quad` holds sign `neg`, exponent $e \in \mathbb{Z}$, and four 64-bit
words `[w0, w1, w2, w3]` forming the 256-bit integer
$M = w_0 2^{192} + w_1 2^{128} + w_2 2^{64} + w_3 \in [2^{255}, 2^{256})$
(leading bit of $w_0$ is $1$). Its value is

$$
v = (-1)^{\text{neg}} \cdot M \cdot 2^{e - 255}, \qquad 2^{e} \le |v| < 2^{e + 1}.
$$

Zero is represented canonically by `words = [0; 4]`, `neg = false`, `exp = 0`.
`norm` scans the five-word input for the first nonzero word, shifts left by its
leading zeros so bit 255 is set, and discards bits below bit 0, truncating by
strictly less than $2^{-255}$ of the normalized magnitude.

## Arithmetic operations

- **Addition (`add`):** Orders operands by `(exp, words)` so the larger comes
  first. When `large.exp - small.exp >= 320`, `small` is below
  $2^{-319}|{\text{large}}|$ and `large` is returned. Otherwise `small` is
  right-shifted into a six-word buffer (retaining one full 64-bit guard word
  below bit 0, discarding less than $2^{-319}|{\text{large}}|$), added or
  subtracted in two's complement, and normalized by `norm`, which truncates
  by less than $2^{-255}$ of the normalized sum.
- **Multiplication (`mul`) and powers (`pow`):** Computes the exact eight-limb
  product of the two 4-word significands and passes the top five words to
  `norm`. Because $2^{510} \le M_a M_b < 2^{512}$, the top bit sits in word 0
  at bit 63 or bit 62, so keeping five words guarantees at least 318 bits
  before truncation to 256 bits (relative error $< 2^{-255}$). `pow` squares
  and multiplies in binary exponentiation.
- **Reciprocal (`recip`):** Scales the significand to $a \in [1, 2)$, forms a
  binary64 approximation $h$ within $2^{-52}a$ from the top word `w0`, and
  seeds $r_0 = \operatorname{RN}(1/h)$ satisfying $|1 - a r_0| < 2^{-51}$.
  Three Newton iterations $r_{k + 1} = r_k(2 - a r_k)$ square the residual at
  each step up to at most $8 \cdot 2^{-255}$ from `mul`/`add` truncation:
  $|1 - a r_1| < 2^{-101}$, $|1 - a r_2| < 2^{-201}$, and
  $|1 - a r_3| < 2^{-250}$. Restoring sign and exponent `-self.exp` is exact.
- **Square root (`sqrt`):** Splits $e = 2h + p$ with $p \in \lbrace 0, 1\rbrace$
  so $u = 2^p m \in [1, 4)$, forms a binary64 seed
  $r_0 = \operatorname{RN}(1/\sqrt{u_{\text{hi}}})$ with
  $|r_0\sqrt{u} - 1| < 2^{-51}$, and runs three inverse-square-root Newton
  steps $r_{k+1} = \frac{1}{2}r_k(3 - u r_k^2)$ (each squaring the residual up
  to at most $12 \cdot 2^{-255}$ from `mul`/`add` truncation, yielding
  $|r_3\sqrt{u} - 1| < 2^{-250}$). Multiplying by $u$ and scaling by $h$ gives
  $\sqrt{v}$ within $2^{-249}\sqrt{v}$.
- **Elementary functions (`exp`, `ln`, `sin_cos_pi`, `sin_cos_rad`):**
  - `exp` reduces $v = k\ln 2 + 16w$ ($|w| \le \frac{1}{32}\ln 2$) using
    certified 256-bit `LN_2_QUAD` (carrying $|k|\cdot 2^{-255} \le |v|\cdot 2^{-254}$
    into $16w$ from rounding $k\ln 2$), evaluates
    $\sum_{j=0}^{30} w^{j}/j!$ (tail $< 2^{-265}$), squares four times, and
    scales by $2^{k}$, giving relative error $< 2^{-250} + |v|\cdot 2^{-253}$.
  - `ln` writes $v = 2^{e}m$ with $m \in [1/2, 1)$ and sums
    $\ln m = -2\sum_{k=0}^{86} u^{2k+1}/(2k+1)$ for
    $u = (1 - m)/(1 + m) \le 1/3$ (tail $< 2^{-265}$).
  - `sin_cos_pi` and `sin_cos_rad` reduce modulo $\pi/2$ using certified
    256-bit `PI_QUAD` and sum 28 Taylor terms on $|r| \le \pi/4$ (tail
    $< 2^{-265}$).
- **Conversion to `Wide` (`to_wide`):** Extracts the top 53 bits of `w0` into
  $h \in [1, 2)$ and the next 53 bits across `w0` and `w1` into
  $l \in [0, 2^{-52})$, discarding strictly less than $2^{-105}$ of the
  normalized significand.

## Rounding to binary64 (`round`)

- Zero or $e < -1075$ gives signed zero ($|v| < 2^{-1075}$, strictly below half
  the least subnormal).
- $e > 1023$ gives signed infinity ($|v| \ge 2^{1024}$ exceeds the overflow
  threshold).
- Otherwise `shift = 11 + max(0, -1022 - e)` lies in $[11, 64]$, so
  `u128::from(head) >> shift` extracts the 53-bit normal (or subnormal, or
  $0$ at `shift = 64`) significand from `w0`, with the
  exact midpoint bit at `shift - 1`, low bits in `w0`, and sticky OR of
  `a | b | c`. Rounding up iff remainder exceeds midpoint or ties with nonzero
  sticky / odd significand yields round-to-nearest-even across every binade
  boundary, including carry from normal or subnormal into the next exponent.
