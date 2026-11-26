# Square root and reciprocal square root

Formats: binary32 ($p = 24$) and binary64 ($p = 53$), $u = 2^{-p}$.
Errors are in ULPs of the exact value $z$: for
$z \in [2^e, 2^{e+1})$, $\operatorname{ulp}(z) = 2^{e - p + 1}$.

| Function | binary64 | binary32 |
|---|---|---|
| `sqrt` | 0.5 ULP (correctly rounded) | 0.5 ULP (correctly rounded) |
| `rsqrt` | $< 0.5 + \frac{1}{2\sqrt{2}}$ ($< 0.854$ ULP) | $< 0.5 + \frac{1}{2\sqrt{2}}$ ($< 0.854$ ULP) |

## `sqrt`

With `std`, `f32::sqrt` and `f64::sqrt` are IEEE 754-2019 §5.4.1
squareRoot, correctly rounded with $\sqrt{-0} = -0$ and NaN below zero.
Without `std`, x86 targets with SSE2 use `sqrtsd` and `sqrtss`, `AArch64`
targets with NEON use `fsqrt`, and wasm32 targets with SIMD128 use
`f64x2.sqrt` and `f32x4.sqrt` on the first lane; each is that IEEE operation
(Intel SDM, SQRTSD and SQRTSS; Arm Architecture Reference Manual, FSQRT
(scalar); WebAssembly Core Specification, $\operatorname{fsqrt}$). Other targets, and the unit tests of the `no_std` build, use the
integer kernels below.

**Binary64.** NaN, zeros, negative values, and $+\infty$ are returned
directly with these rules. A positive subnormal $x$ is multiplied by
$2^{54}$, which is exact because the product is normal, and the result's
exponent is lowered by 27; scaling by a power of two commutes with rounding in
the normal range, and every root is at least $2^{-537}$, so the result is
normal.

For normal $x$ with exponent field $F$ and significand
$M \in [2^{52}, 2^{53})$, let $E = F - 1023$, $o = E \bmod 2$, and
$m = M 2^{o - 52} \in [1, 4)$, so that $x = m 4^{(E - o)/2}$. With
$N = m 2^{104} \in [2^{104}, 2^{106})$, an integer,
$\sqrt{x} = \sqrt{N} 2^{(E - o)/2 - 52}$ with $\sqrt{N} \in [2^{52}, 2^{53})$,
so binary64 values near $\sqrt{x}$ are the integers times
$2^{(E - o)/2 - 52}$, and rounding $\sqrt{x}$ to nearest is rounding
$\sqrt{N}$ to the nearest integer.

*Fixed point.* A value $v$ held in format $f$ is the 64-bit integer
$v 2^{f}$; $m$ has format 62. The high product
$H(a, b) = \lfloor ab/2^{64} \rfloor$ of values in formats $f_a$ and $f_b$ is
their product in format $f_a + f_b - 64$, less $\theta 2^{-(f_a + f_b - 64)}$
with $\theta \in [0, 1)$.

*Seed.* The parity of $F$ and the leading six fraction bits select a cell
$[a, b)$ of width $1/64$ in $[1, 2)$ or $1/32$ in $[2, 4)$. Its word in
`ROOT_RECIPROCALS` is the integer nearest $2^{17}/(\sqrt{a} + \sqrt{b})$, which
balances $r_{0}\sqrt{m} - 1$ at the two ends; $r_{0}$ is that word times
$2^{-16}$, in format 64.

*Iteration.* Goldschmidt's iteration for $\sqrt{m}$ and $1/\sqrt{m}$
(Goldschmidt, *Applications of division by convergence*, MIT, 1964;
Markstein, *IA-64 and Elementary Functions*, 2000) starts from
$s_{0} = H(m, r_{0})$ and $d_{0} = H(m, r_{0}^2)$ in parallel (using the exact
squares `ROOT_RECIPROCAL_SQUARES`), and repeats

$$
d = H(s, r), \qquad u = 3 - d, \qquad r \leftarrow H(r, u), \qquad s \leftarrow H(s, u).
$$

Here $u$ has the format $f_u$ of $d$, and $H(r, u)$ holds $ru/2$ in format
$f + f_u - 63$ when $r$ has format $f$; likewise for $s$. The first step
($f_u = 62$) shifts both left by one, back to formats 64 and 62; the second
($f_u = 62$) keeps formats 63 and 61; a final step forms $d$ in format 60 and
$s$ in format 58.

Without truncation $s/r = m$ is invariant, and
$g = r\sqrt{m} = s/\sqrt{m}$ follows $g' = g(3 - g^2)/2$, so that
$1 - g' = t^2(3 - t)/2$ with $t = 1 - g$. Write the truncated values as
$r\sqrt{m} = g + \alpha$ and $s/\sqrt{m} = g + \beta$, where $g$ follows the exact
sequence from $g_{0} = r_{0}\sqrt{m}$, $\alpha_{0} = 0$, and
$\beta_{0} \in [-2^{-62}/\sqrt{m}, 0]$. If $d$ is truncated at $2^{-f_d}$,
then $u = 3 - g^2 - \Delta$ with
$\Delta = g(\alpha + \beta) + \alpha\beta - \theta 2^{-f_d}$, and

$$
\alpha' = \frac{\alpha(3 - g^2) - (g + \alpha)\Delta}{2} - \theta_{r} 2^{-f_r}\sqrt{m},
\qquad
\beta' = \frac{\beta(3 - g^2) - (g + \beta)\Delta}{2} - \theta_{s} \frac{2^{-f_s}}{\sqrt{m}},
$$

where $f_r$ and $f_s$ are the formats of the high products before any shift.
`root.py` propagates $t$ (by monotonicity) and $\alpha$, $\beta$ (as balls)
over eight pieces of each cell. Every $r$ stays below 1 in format 64 and
every $s$ below the bound of its format, and the final $s$ satisfies

$$
-1.993 < 2^{58}(s - \sqrt{m}) < 0.939 .
$$

*Rounding.* Let $S = s 2^{58}$ and $e = \lfloor (S - 1)/2^{6} \rfloor$. Then
$S - 1 \le 2^{58}\sqrt{m}$ gives $e \le \sqrt{N}$, and
$e > (S - 1)/2^{6} - 1 > \sqrt{N} - (1.993 + 1)/2^{6} - 1 > \sqrt{N} - 1.5$.
The integer nearest $\sqrt{N}$ is therefore $e$ or $e + 1$, and it is $e + 1$
exactly when $\sqrt{N} > e + \tfrac12$:

$$
\sqrt{N} > e + \tfrac12 \iff N > e^2 + e + \tfrac14 \iff N - e^2 > e,
$$

while $\sqrt{N} = e + \tfrac12$ is impossible because $(e + \tfrac12)^2$ is
not an integer.

As $0 \le N - e^2 < 3e + 2.25 < 2^{64}$, the difference of the low words
$m 2^{42} \bmod 2^{64}$ and $e^2 \bmod 2^{64}$ is exact. The rounded
significand $R = e + [N - e^2 > e]$ lies in $[2^{52}, 2^{53}]$ and is encoded
as $(q - 1) 2^{52} + R$ with the result field
$q = (E - o)/2 + 1023 = \lfloor (F + 1023)/2 \rfloor$, lowered by 27 for a
lifted subnormal; a carry to $2^{53}$ becomes the next power of two.

**Binary32.** The binary32 operand is exact in binary64, the binary64 root is
correctly rounded as above, and narrowing rounds it to nearest. Figueroa,
*When is double rounding innocuous?*, ACM SIGNUM Newsletter 30(3), 1995: for
the square root, $\operatorname{RN_q}(\operatorname{RN_p}(\sqrt{x})) = \operatorname{RN_q}(\sqrt{x})$ whenever $p \ge 2q + 2$; here
$53 \ge 50$. Square roots of binary32 values lie in
$[2^{-74.5}, 2^{64})$, normal in binary32.

## `rsqrt`

$y = \operatorname{RN}(\sqrt{q})$ with $q = \operatorname{RN}(1/x)$, both in
the operand's format, for $x \in [2^{e_{\min}}, 2^{-e_{\min}}]$
($e_{\min} = -126$ for binary32, $-1022$ for binary64). One unsigned
comparison of the word selects this range; it excludes zeros, subnormals,
negative values, infinities, and NaNs.

**Other operands.** IEEE 754-2019 §9.2.1 rSqrt: negative values and NaN give
NaN; $\pm 0 \mapsto 1/\sqrt{\pm 0} = \pm\infty$; $+\infty \mapsto +0$. A
finite $x$ outside the range is multiplied by $2^{2k}$ ($x < 1$) or
$2^{-2k}$ ($x > 1$), with $k = 24$ for binary32 and $k = 54$ for
binary64. The scaled value lies in the range: binary64 subnormals
$x \ge 2^{-1074}$ map into $[2^{-966}, 2^{-914}]$, and
$x \in (2^{1022}, 2^{1024})$ into $(2^{914}, 2^{916})$; binary32 maps
$[2^{-149}, 2^{-126})$ into $[2^{-101}, 2^{-78})$ and $(2^{126}, 2^{128})$
into $(2^{78}, 2^{80})$. Both multiplications by powers of two are exact
because their results are normal, and
$1/\sqrt{x 2^{\pm 2k}} = 2^{\mp k}/\sqrt{x}$, so multiplying the scaled result
by $2^{\pm k}$ is exact as well (every result lies in
$[2^{-512}, 2^{537}]$ or $[2^{-64}, 2^{75}]$). The bound below therefore holds
on the whole domain.

**Bound.** Let $z = 1/\sqrt{x} \in [2^e, 2^{e+1})$, so
$\operatorname{ulp}(z) = 2^{e - p + 1} = 2u \cdot 2^e$ and
$1/x = z^2 \in [2^{2e}, 2^{2e+2})$. Since $x$ and $1/x$ are normal,
$q = \operatorname{RN}(1/x)$ rounds to nearest in the binade of $z^2$.
If $z = 2^e$ or $z = \sqrt{2}\cdot 2^e$, then $z^2$ is an exact power of two,
$q = z^2$, and $|y - z| \le \tfrac12\operatorname{ulp}(z)$. Otherwise split
the binade at $\sqrt{2}\cdot 2^e$:

- $z \in (2^e, \sqrt{2}\cdot 2^e)$: $z^2 \in (2^{2e}, 2^{2e+1})$, whose
  endpoints are representable, so $q \in [2^{2e}, 2^{2e+1}]$,
  $|q - z^2| \le \tfrac12\operatorname{ulp}(2^{2e}) = u \cdot 2^{2e}$, and
  $\sqrt{q} \in [2^e, \sqrt{2}\cdot 2^e]$. Hence

$$
|\sqrt{q} - z| = \frac{|q - z^2|}{\sqrt{q} + z} < \frac{u \cdot 2^{2e}}{2 \cdot 2^e} = \frac{1}{4}\operatorname{ulp}(z).
$$

  Since $\sqrt{q} \in [2^e, 2^{e+1})$, rounding adds at most
  $\tfrac12\operatorname{ulp}(z)$, giving $|y - z| < 0.75\operatorname{ulp}(z)$.
- $z \in (\sqrt{2}\cdot 2^e, 2^{e+1})$: $z^2 \in (2^{2e+1}, 2^{2e+2})$, so
  $q \in [2^{2e+1}, 2^{2e+2}]$,
  $|q - z^2| \le \tfrac12\operatorname{ulp}(2^{2e+1}) = 2u \cdot 2^{2e}$, and
  $\sqrt{q} \in [\sqrt{2}\cdot 2^e, 2^{e+1}]$. Hence

$$
|\sqrt{q} - z| = \frac{|q - z^2|}{\sqrt{q} + z} < \frac{2u \cdot 2^{2e}}{2\sqrt{2}\cdot 2^e} = \frac{1}{2\sqrt{2}}\operatorname{ulp}(z).
$$

  If $\sqrt{q} < 2^{e+1}$, rounding adds at most $\tfrac12\operatorname{ulp}(z)$,
  giving $|y - z| < (\tfrac12 + \tfrac{1}{2\sqrt{2}})\operatorname{ulp}(z)$;
  if $\sqrt{q} = 2^{e+1}$, then $y = 2^{e+1} = \sqrt{q}$ is exact and
  $|y - z| < \tfrac{1}{2\sqrt{2}}\operatorname{ulp}(z)$.

Hence $|y - z| < (\tfrac12 + \tfrac{1}{2\sqrt{2}})\operatorname{ulp}(z) < 0.854\operatorname{ulp}(z)$
in both formats.
