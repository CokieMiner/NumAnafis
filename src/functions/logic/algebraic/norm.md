# Euclidean norm and the complex functions built on it

`hypot(x, y)` approximates $N = \sqrt{S}$ with $S = x^2 + y^2$. For
$z = x + iy$, complex `signum` approximates $z/|z|$, `sqrt` the principal
root $\sqrt z = T + i \operatorname{sign}(y)|y|/(2T)$ for $x \ge 0$ (the parts
swapped for $x < 0$) with $T = \sqrt{(|x| + |z|)/2}$, and `rsqrt` the
reciprocal $\overline{\sqrt z}/|z|$. Errors are in ulps of the exact value,
per component (`multiplier.md` notation, $u = 2^{-53}$ for binary64).

| Function | binary64 (both multipliers) | binary32 |
|---|---|---|
| `hypot` | $\le 0.5 + 2^{-49}$; correctly rounded for two subnormals | $\le 0.5 + 2^{-28}$ |
| complex `signum` | $\le 0.5 + 2^{-47}$ | $\le 0.5 + 2^{-27}$ |
| complex `sqrt` | $\le 0.5 + 2^{-47}$ | $\le 0.5 + 2^{-27}$ |
| complex `rsqrt` | $\le 0.5 + 2^{-46}$ | $\le 0.5 + 2^{-26}$ |

A binary64 complex component in the subnormal range is within
$0.75 + 2^{-48}$ ULP (`rsqrt`: $0.75 + 2^{-47}$) of the subnormal grid. Special values of `hypot` follow
IEEE 754-2019 §9.2: an infinite operand gives $+\infty$ even with a NaN,
another NaN operand gives NaN, and two zeros give $+0$. Overflow gives
$+\infty$.

## Binary64 moderate path

Both operands are zero or in $[2^{-450}, 2^{450}]$, not both zero. Squares lie
in $[2^{-900}, 2^{900}]$. Every operand and every computed root $r$ is at least
$2^{-450}$, so its ulp is at least $2^{-502}$. Exact squares and their errors
are therefore multiples of $2^{-1004}$, and every nonzero intermediate value
is a sum or rounding of such multiples below $2^{902}$. This is hypothesis
(R) of `multiplier.md`, so both multipliers return exact products.

**Double-word sum.** $(x^2_h, x^2_l)$ and $(y^2_h, y^2_l)$ are the exact
squares, with $|x^2_l| \le u x^2_h$. $(s, t) = \text{TwoSum}(x^2_h, y^2_h)$
has $|t| \le us$, and both terms are nonnegative, so
$x^2 + y^2 \le (1 + u)(x^2_h + y^2_h) \le (1 + u)^2 s$. Exactly
$S = s + t + x^2_l + y^2_l$, and

$$
\ell = \operatorname{RN}\bigl(t + \operatorname{RN}(x^2_l + y^2_l)\bigr), \qquad
S' = s + \ell = S + \epsilon, \qquad |\epsilon| \le 3.1u^2 s,
$$

since $|\ell - (t + x^2_l + y^2_l)| \le u \cdot u(1 + u)^2 s + u(|t| + 1.01us) \le 3.1u^2 s$.
Thus $|\ell| \le 2.1us$ and $S \in [(1 - 2.1u)s, (1 + 2.1u)s]$.

**Root and remainder.** $r = \operatorname{RN}(\sqrt{s})$, so
$|r - \sqrt s| \le u\sqrt s$ and $r^2 = s(1 + \theta)$ with
$|\theta| \le 2.01u$. The exact square $(q_h, q_l)$ of $r$ has
$q_h = \operatorname{RN}(r^2)$ within a factor $1 \pm 3.1u$ of $s$. By
Sterbenz's lemma $s - q_h$ is exact, and $|s - q_h - q_l| = |s - r^2| \le 2.01us$.

The kernel forms $\hat\rho$ via `exact_mul_add(-r, r, s) + l` for
$\rho = S' - r^2 = (s - r^2) + \ell$, with $|\rho| \le 4.11us$. The two
roundings (`Fma`: single fused rounding of $s - r^2$; `Dekker`:
$\operatorname{RN}((s - q_h) - q_l)$) give
$|\hat\rho - \rho| \le u \cdot 2.01us + u \cdot 4.12us \le 6.2u^2 s$.

**Correction.** Exactly,

$$
\sqrt{S'} = r + \frac{\rho}{r + \sqrt{S'}}, \qquad c = \operatorname{RN}\Bigl(\frac{\hat\rho}{2r}\Bigr),
$$

where $2r$ is exact and $|\sqrt{S'} - r| \le |\rho|/(r + \sqrt{S'}) \le 2.06u\sqrt s$.
The error $c - (\sqrt{S'} - r)$ splits into three terms:

- $|\hat\rho - \rho|/(2r) \le 3.11u^2\sqrt s$;
- $|\rho|\thinspace|1/(2r) - 1/(r + \sqrt{S'})| = |\rho|\thinspace|\sqrt{S'} - r|/(2r(r + \sqrt{S'})) \le 4.11us \cdot 2.06u\sqrt s/(3.99 s) \le 2.13u^2\sqrt s$;
- the rounding of the quotient adds at most $u \cdot 2.07u\sqrt s$.

So $|c - (\sqrt{S'} - r)| \le 7.33u^2\sqrt s$. Finally
$|\sqrt{S'} - \sqrt S| \le |\epsilon|/(2\sqrt{S}) \le 1.56u^2\sqrt s$, so
$v = r + c$ satisfies

$$
|v - N| \le 8.9u^2\sqrt s \le 8.91u^2 N < 2^{-49.8}\operatorname{ulp}(N).
$$

The result $\operatorname{RN}(v)$ is within $0.5 + 2^{-49}$ ULP, by the
binade argument of `quotient.md` (staying in the binade adds half an ulp,
crossing up rounds to the power of two, and crossing down halves the spacing).

## Binary64 other operands

- **Special values** as stated above. Two zeros give $+0$.
- **Two subnormal operands** (the larger below $2^{-1022}$): $|x| = X 2^{-1074}$
  and $|y| = Y 2^{-1074}$ with integers $X, Y < 2^{52}$, and
  $N = 2^{-1074}\sqrt{X^2 + Y^2}$ with $X^2 + Y^2 < 2^{105}$. Let
  $k = \lfloor\sqrt{X^2 + Y^2}\rfloor$ (`isqrt`). The root exceeds $k + \tfrac12$
  iff $X^2 + Y^2 > k^2 + k + \tfrac14$, iff $X^2 + Y^2 - k^2 > k$ for
  integers, and never equals it. So rounding $k$ up in that case gives the
  nearest integer $K < 2^{53}$. Binary64 values below $2^{-1021}$ are
  spaced by $2^{-1074}$, and the word $K$ encodes $K 2^{-1074}$ (exponent
  field 1 for $K \ge 2^{52}$). The result is correctly rounded.
- **Otherwise** the larger magnitude $L$ is at least $2^{-1022}$. Let
  $e$ be its exponent (`binary.md`), $L' = L 2^{-e} \in [1, 2)$ (exact), and
  $\sigma = \operatorname{RN}(|{\text{smaller}}| 2^{-e})$.
  - If $\sigma < 2^{-450}$, the smaller magnitude is below $2^{-450} L$, so
    $L \le N < L(1 + 2^{-901})$. The distance to $L$ is below
    $2^{-900}\operatorname{ulp}(L)$, and $L$ is returned, which is
    correctly rounded.
  - Otherwise $\sigma$ is normal, hence exact, and the moderate path on
    $(L', \sigma)$ gives $r'$ within $0.5 + 2^{-49}$ ULP of
    $N 2^{-e} \in [1, 2\sqrt 2)$. Since $N \ge L \ge 2^{-1022}$, scaling by
    $2^e$ (`binary.md`) is exact unless it overflows, where it gives
    $+\infty$.

## Binary32

The operands are widened to binary64, where the squares are exact (at most 48
bits, exponents in $[-298, 256]$). Then $S_{64} = \operatorname{RN_{53}}(S)$,
and $\operatorname{RN_{53}}(\sqrt{S_{64}})$ is within a relative
$(1 + u)^{1/2}(1 + u) - 1 \le 1.51u$ of $N$. Narrowing as in
`product.md`, with this relative error, gives at most
$0.5 + 1.51 \cdot 2^{-29} < 0.5 + 2^{-28}$ binary32 ULP, including binary32
subnormal results and overflow. An infinite operand returns $+\infty$ first.
Otherwise a NaN propagates through the binary64 arithmetic.

## Complex functions: binary64 building blocks

The moderate hypothesis is that both moduli are zero or in
$[2^{-450}, 2^{452}]$, not both zero, and that a numerator is zero or in that
range. Every value below is then a sum, product, or rounding of multiples of
$2^{-1004}$ below $2^{904}$, which is (R).

**Norm.** `norm` returns the root $r$ and the remainder $\hat\rho$ of the
moderate path above. With $c = \operatorname{RN}(\hat\rho \operatorname{RN}(\operatorname{RN}(1/r)/2))$,
which equals $\tfrac{\hat\rho}{2r}(1 + \epsilon_c)$ with $|\epsilon_c| \le 2.01u$,
the analysis of `hypot` holds with $2.01u$ in place of $u$ for the last
rounding of the correction. So $|r + c - |z|| \le 11u^2|z|$ and
$|c| \le 2.1u r$.

**Division.** `Multiplier::divide` computes the quotient of double words
$(n_h, n_l)$ and $(d_h, d_l)$ with $i = \operatorname{RN}(1/d_h)$, as in
the division step of `quotient.md`. Let $Q' = (n_h + n_l)/(d_h + d_l)$, with
$|n_l| \le \alpha u|n_h|$ and $|d_l| \le \beta u d_h$. The same steps give:

- $|n_h - q_0 d_h| \le 2.01u|n_h|$ and $|R^\ast| \le r^\ast u|n_h|$ with
  $r^\ast = 2.01 + \alpha + \beta(1 + 2.01u)$;
- the remainder roundings total at most
  $(2.01 + [\alpha > 0](2.01 + \alpha) + \beta + r^\ast + 0.05)u^2|n_h|$;
- $|i - 1/(d_h + d_l)| \le (1 + \beta + 0.01)u/d_h$.

Counting the separate rounding of $\hat R i$ (at most $r^\ast u^2|n_h/d_h|$)
under `Dekker` or when kept as a double word, the value before the last
rounding is within:

| Caller | $\alpha$ | $\beta$ | Pre-rounding bound |
|---|---|---|---|
| `signum` | $0$ | $2.1$ | $26u^2\vert Q'\vert$ |
| `SquareRoot::parts` (`LOW = false`) | $0$ | $2.6$ | $31u^2\vert Q'\vert$ (low word $\le 4.7u\vert e\vert$) |
| `rsqrt` | $4.7$ | $2.1$ | $56u^2\vert Q'\vert$ |
| `SquareRoot::parts` (`LOW = true`) | $1.01$ | $3.6$ | $53u^2\vert Q'\vert$ |
| `complex_base.md` envelope | $\le 5$ | $\le 2.8$ | $71u^2\vert Q'\vert$ |

**Root parts.** `SquareRoot::parts(a, b, n)` with moduli $a = |x|$, $b = |y|$
(low words zero):

1. $(r, c)$ is the norm: $|r + c - |z|| \le 11u^2|z|$ and $|c| \le 2.07ur$.
2. $(a_h, a_e) = \text{TwoSum}(a, r)$ and $a_l = \operatorname{RN}(a_e + c)$.
   Both terms are nonnegative, so $a_h + a_l = A(1 + \epsilon_A)$ for
   $A = a + |z|$, with $|\epsilon_A| \le 11u^2 + 3.1u^2 = 14.1u^2$, and
   $|a_l| \le 3.1u a_h$. Halving is exact.
3. $t_0 = \operatorname{RN}(\sqrt{a_h/2})$ is corrected by the remainder
   $\rho_T = (a_h/2 - t_0^2) + a_l/2$ (with $|\rho_T| \le 5.11u(a_h/2)$) via
   `exact_mul_add(-t_0, t_0, a_h/2) + a_l/2` and $i = \operatorname{RN}(0.5/t_0)$,
   which is bit-identical to $\operatorname{RN}(1/(2t_0))$. The same argument
   as for `hypot` (remainder rounding $3.6u^2$, curvature $3.3u^2$, two
   roundings of $\tau$ $5.2u^2$, plus half of $\epsilon_A$ $7.1u^2$) gives
   $|t_0 + \tau - T| \le 19.2u^2 T$ with $|\tau| \le 2.6u t_0$.
4. $n/(2T)$ is the division above with numerator $(n, 0)$ and denominator
   $(2t_0, 2\tau)$ ($\beta = 2.6$), kept as the double word
   $(e, \operatorname{RN}(\hat R i))$. Its sum is within
   $31u^2 + 19.2u^2 \le 51u^2$ of $n/(2T)$, relative, and the low word is at
   most $4.7u|e|$.

**Low words.** `SquareRoot::parts` with `LOW` takes double-word moduli
$a_h + a_l$, $b_h + b_l$ and numerator $n_h + n_l$, with
$|a_l| \le 1.01u a_h$, $|b_l| \le 1.01u b_h$, and $|n_l| \le 1.01u n_h$ (the
complex `hypot`, `complex_hypot.md`). The moderate hypothesis is that of the
moduli' high words.

The norm adds the cross terms
$\kappa = \operatorname{RN}(a_h a_l + \operatorname{RN}(b_h b_l))$ to the
remainder as $\operatorname{RN}(\hat\rho + 2\kappa)$. With `Dekker` rounding
$a_h a_l$ first, the two product roundings sum to at most
$1.01u^2(a_h^2 + b_h^2) \le 1.02u^2 s$, and the sum adds $1.02u^2 s$, so
$\kappa$ is within $2.04u^2 s$. The sum $\hat\rho + 2\kappa$, below $6.15us$,
adds $6.16u^2 s$, and the dropped $a_l^2 + b_l^2$ is at most $1.03u^2 s$,
giving $|r + c - |z|| \le 21.3u^2|z|$ and $|c| \le 3.1ur$.

The low word of $|x|$ joins the sum as
$\operatorname{RN}(a_e + \operatorname{RN}(c + a_l))$, within
$4.11u^2 A + 5.11u^2 A$, so $|\epsilon_A| \le 30.5u^2$ and
$|a_l'| \le 5.2u a_h$; then $|\tau| \le 3.6u t_0$ and
$|t_0 + \tau - T| \le 33.5u^2 T$. The numerator's low word joins the remainder
of the quotient, which is the division above with $\alpha = 1.01$ and
$\beta = 3.6$: $53u^2$, and with $T$'s $33.5u^2$, at most $87u^2$ for the small
part.

**Assembly.**

- **`sqrt`.** The parts are $\operatorname{RN}(t_0 + \tau)$ and
  $\operatorname{RN}(e + \operatorname{RN}(\hat R i))$, within $19.2u^2$ and
  $51u^2$ of $T$ and $|y|/(2T)$ before their last rounding.
- **`rsqrt`.** Each part's double word is divided by the norm $(r, c)$ with
  $i = \operatorname{RN}(1/r)$. The numerator errors ($19.2u^2$, $51u^2$),
  the norm's $11u^2$, and the division's $56u^2$ ($\alpha = 4.7$, $\beta = 2.1$)
  give at most $118u^2$ relative. `rsqrt` takes this path for moduli zero or in
  $[2^{-387}, 2^{387}]$: $|z| \le 2^{387.5}$ and $T \le \sqrt{|z|}$, so a
  nonzero small part $|y|/(2T|z|)$ is at least $2^{-969.25}$ and the large
  part at least $2^{-194}$. The quotients are normal, and so are the partial
  products of $q_0 d_h$, multiples of $2^{-104}$ times a numerator of at
  least $2^{-582}$. Only the `Dekker` product $\hat R i$ can be subnormal,
  rounded within $2^{-1075} \le 2u^2$ of the small part: at most $120u^2$.
- **`signum`.** Each component (exact numerator) is divided by $(r, c)$: at
  most $26u^2 + 11u^2 = 37u^2$.

Since $|v| < 2^{53}\operatorname{ulp}(v)$, a relative error $\varepsilon$ is
below $2^{53}\varepsilon$ ulp before the last rounding, and that rounding
adds half an ulp by the binade argument of `quotient.md`. For `sqrt` and
`signum`, $51u^2 < 2^{-100.32}$ gives $2^{53}\cdot 51u^2 < 2^{-47.32}$ and so
$0.5 + 2^{-47}$ ULP; for `rsqrt`, $120u^2 < 2^{-99.09}$ gives $2^{-46.09}$ and
so $0.5 + 2^{-46}$ ULP. The square
root's parts go to the real and imaginary components by the sign of $x$,
with the sign of $y$ (of $-y$ for `rsqrt`) on the imaginary part. A
`signum` component copies the sign of its numerator, which only fixes the
sign of zeros.

## Complex functions: binary64 other operands

- **Special values.** For `signum`: a NaN component gives NaN, a zero is
  returned unchanged, and infinities give $(\pm1, \pm0)$ or
  $(\pm\tfrac{1}{\sqrt2}, \pm\tfrac{1}{\sqrt2})$. For `sqrt`: the values of
  C11 Annex G (G.6.4.2), and $+0 \pm 0i$ for zeros. `rsqrt` gives the Annex G
  reciprocal (`quotient.md`) of `sqrt`'s value.
- **`signum`, scaled.** Both components are multiplied by $2^{-e}$, where
  $e$ is the larger one's exponent. If the scaled smaller one is below
  $2^{-450}$, the larger component's value lies in $(1 - 2^{-901}, 1]$ and
  rounds to $\pm1$. The smaller is the IEEE quotient by the larger magnitude,
  which is within a relative $2^{-900}$ of the exact value. Otherwise the
  moderate kernel runs on exact scaled components, and the results are normal.
- **`sqrt` and `rsqrt`, scaled.** Both moduli are multiplied by
  $2^{-2h}$, so the larger lies in $[1, 4)$, and the parts are multiplied
  back by $2^{h}$ (`sqrt`) or $2^{-h}$ (`rsqrt`).
  - **Both moduli at least $2^{-450}$ after scaling.** The parts are normal
    (at least $2^{-454}$ before rescaling), so the rescaling is exact.
  - **A negligible real part.** It is replaced by zero. This changes $|z|$ and
    $T$ by a relative $2^{-901}$ at most.
  - **A negligible nonzero imaginary part.** It is dropped from the norm (the
    same change), and $|y|$ enters the division scaled to $[1, 2)$ by its
    own exponent. The small part is then rescaled by `scale` (`binary.md`). That
    is exact for a normal result. For a subnormal result it adds half a
    subnormal ulp to at most $(0.5 + 2^{-k})\operatorname{ulp}(q)2^E$ for the
    exact scaled part $q$, with $k = 47$ (`sqrt`) or $46$ (`rsqrt`). A subnormal
    $q 2^E$ has $\operatorname{ulp}(q) 2^E \le 2^{-1075}$, half a subnormal
    ulp, which gives $0.5 + \tfrac12(0.5 + 2^{-k}) = 0.75 + 2^{-k - 1}$:
    $0.75 + 2^{-48}$ for `sqrt` and $0.75 + 2^{-47}$ for `rsqrt`.

## Complex functions: binary32

Components are widened to binary64, where the squares are exact. The binary64
norm $\operatorname{RN}(\sqrt{\operatorname{RN}(S)})$ has relative error at most
$1.51u$.

- **`signum`.** Each component is one more division: $2.52u$.
- **`sqrt`.** $|x| + |z|$ has error at most $2.52u$, relative, since both terms
  are nonnegative. The square root of its half is within $2.27u$, and
  $|y|/(2T)$ within $3.28u$.
- **`rsqrt`.** The parts divided by the norm (the product $2T|z|$ rounded once
  for the small part) are within $4.78u$ and $5.79u$.

Narrowing as in `product.md` gives $0.5 + 2.52 \cdot 2^{-29}$,
$0.5 + 3.28 \cdot 2^{-29}$, and $0.5 + 5.79 \cdot 2^{-29}$ binary32 ULP, so the
stated bounds. Binary64 has the range for every binary32 operand: no overflow,
and no binary64 underflow. Zero and nonfinite operands take the binary64
kernel, whose results are exact in binary32 (zeros, infinities, NaN, and
$\pm1$), except the diagonal $\tfrac{1}{\sqrt2}$, which is narrowed once.
