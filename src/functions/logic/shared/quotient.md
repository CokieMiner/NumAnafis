# Complex quotient

$\dfrac{a + bi}{c + di} = \dfrac{N_1}{D} + \dfrac{N_2}{D} i$ with
$N_1 = ac + bd$, $N_2 = bc - ad$, $D = c^2 + d^2$. Errors are per
component, in ulps of the exact component (`multiplier.md` notation,
$u = 2^{-53}$).

| Format | Bound per component |
|---|---|
| binary64, normal results (both multipliers) | $\le 0.5 + 2^{-47}$ ULP |
| binary64, subnormal results | $\le 0.75 + 2^{-48}$ ULP of the subnormal grid |
| binary32 | $\le 0.5 + 2^{-27}$ ULP |

Overflow returns the signed infinity of the rounded scaled result.

## Binary64 fast path

Every component is zero or has magnitude in $[2^{-200}, 2^{200}]$, and
$c, d$ are not both zero. Nonzero products then lie in $[2^{-400}, 2^{400}]$
and $D \in [2^{-400}, 2^{401}]$. A nonzero numerator is a multiple of
$2^{-504}$. With $M = \max(|c|, |d|)$, $D \le 2M^2$.

If the numerator is a single product (a zero component of $a + bi$), its
quotient is at least $2^{-400}/2^{401}$. Otherwise the larger product is at
least $2^{-200} M$, a cancelling sum keeps at least $2^{-106}$ of it (both
products lie within a factor 2 and are multiples of $2^{-104}$ of the larger's
binade), and $|N_k/D| \ge 2^{-306}/M \ge 2^{-506}$. So nonzero quotients lie
in $[2^{-801}, 2^{401}]$. Every operand of an exact product below (including
$q_0$, $D_h$, and their Veltkamp halves) is then a nonzero multiple of at
least $2^{-853}$ or zero, products of these parts are multiples of at least
$2^{-610}$, and no sum exceeds $2^{403}$: every nonzero intermediate value is
normal and nothing overflows, which is hypothesis (R).

**Exact zeros.** The error below is relative, so a component is zero exactly
when its numerator is. The kernel then returns a zero with the sign of
$\operatorname{RN}(\operatorname{RN}(xy) + \operatorname{RN}(zw))$, the first
error-free sum of the numerator: equal products round equally, so this is the
exact zero with the IEEE sign of the signed products, which the textbook
quotient by $D > 0$ keeps.

**Denominator.** $(c_h, c_l)$ and $(d_h, d_l)$ are the exact squares,
$(D_h, t) = \text{TwoSum}(c_h, d_h)$, $g = \operatorname{RN}(c_l + d_l)$, and
$D_l = \operatorname{RN}(t + g)$. With $|c_l| \le u c_h$, $|d_l| \le u d_h$,
$|t| \le u D_h$, and $c_h + d_h \le (1+u) D_h$:
$|g - (c_l + d_l)| \le u^2 (1+u) D_h$ and
$|D_l - (t + g)| \le u(|t| + |g|) \le 2.1 u^2 D_h$. Hence
$D_h + D_l = D(1 + \eta_D)$ with $|\eta_D| \le 3.2 u^2$, and
$|D_l| \le 2.1 u D_h$.

**Numerators.** For $N = xy + zw$: $(p_1, e_1)$, $(p_2, e_2)$ exact
products, $(s, t) = \text{TwoSum}(p_1, p_2)$, $(v, w) = \text{TwoSum}(e_1, e_2)$,
$(h, l) = \text{TwoSum}(s, v)$, $N_h = h$,
$N_l = \operatorname{RN}(l + \operatorname{RN}(t + w))$. Exactly
$N = h + l + t + w$. Let $P = \max(|p_1|, |p_2|)$, so
$|e_i| \le uP$, $|v| \le 2u(1+u)P$, $|w| \le u|v|$, $|l| \le u|h|$.
A floating-point sum that is not exact has magnitude at least half the larger
operand (Sterbenz's lemma covers opposite signs within a factor 2).

- $t = 0$. Then $\operatorname{RN}(t + w) = w$. If $l = 0$,
  $N_l = w$ and $N_h + N_l = N$. Otherwise $s + v$ is inexact,
  $|h| \ge \max(|s|, |v|)(1-u)/2$, $|l + w| \le u|h| + 2u|h|/(1-u)$, and the
  only rounding gives $|N_h + N_l - N| \le u|l + w| \le 3.1 u^2 |h|$, with
  $|N| \ge (1 - 3.1u)|h|$.
- $t \ne 0$. Then $|s| \ge P(1-u)/2$, $|v| \le 4.1 u |s|$, so
  $|h| \ge (1 - 4.2u)|s|$, $|t| \le u|s|$, $|w| \le 4.1 u^2 |s|$. The two
  roundings give $|N_h + N_l - N| \le u(2+u)(|t| + |w|) + u|l| \le 3.1 u^2 |s|$,
  with $|N| \ge (1 - 6.3u)|s|$.

So $N_h + N_l = N(1 + \eta_N)$ with $|\eta_N| \le 3.2 u^2$, exact when
$N = 0$, and $|N_l| \le 3.2 u |N_h|$.

**Division.** $i = \operatorname{RN}(1/D_h) = (1 + \delta_1)/D_h$,
$q_0 = \operatorname{RN}(N_h i) = (N_h/D_h)(1 + \delta_1)(1 + \delta_2)$. The
exact product $q_0 D_h = P_h + P_l$ has $P_h/N_h \in [(1-u)^3, (1+u)^3]$, so
$N_h - P_h$ is exact (Sterbenz). The remainder
$R^\ast = N_h + N_l - q_0(D_h + D_l)$ is formed as
$\hat R = \operatorname{RN}(-q_0 D_l + \operatorname{RN}(\operatorname{RN}(N_h - q_0 D_h) + N_l))$,
where $\operatorname{RN}(N_h - q_0 D_h)$ is `exact_mul_add` (`multiplier.md`),
and with `Dekker` the product $q_0 D_l$ is rounded before the sum. The exact
terms are $|N_h - q_0 D_h| \le 2.01u|N_h|$, $|q_0 D_l| \le 2.2u|N_h|$, and
$|N_l| \le 3.2u|N_h|$, so the at most four roundings give
$|\hat R - R^\ast| \le (2.01 + 5.21 + 2.2 + 7.41)u^2|N_h| \le 16.9 u^2 |N_h|$.

With $Q' = (N_h + N_l)/(D_h + D_l) = q_0 + R^\ast/(D_h + D_l)$, the value before
the last rounding, $z = q_0 + \hat R i$, satisfies

$$
z - Q' = R^\ast\Bigl(\frac{1 + \delta_1}{D_h} - \frac{1}{D_h + D_l}\Bigr)
+ (\hat R - R^\ast)\frac{1 + \delta_1}{D_h},
$$

where $|R^\ast| \le 7.4u|N_h|$ (from $|Q' - q_0| \le 7.4u|N_h/D_h|$) and the
bracket is at most $3.2u/D_h$. So $|z - Q'| \le 41 u^2 |N_h/D_h|$. With
`Dekker`, $\hat R i$ is rounded before the sum, adding at most
$u|\hat R i| \le 7.5 u^2 |N_h/D_h|$. Since $|Q' - Q| \le 6.5 u^2 |Q|$ and
$|N_h/D_h| \le (1 + 7u)|Q|$, $|z - Q| \le 56 u^2 |Q| < 2^{-47} \operatorname{ulp}(Q)$
(as $|Q| < 2^{53} \operatorname{ulp}(Q)$).

The result is $\operatorname{RN}(z)$. If $z$ stays in the binade of $Q$,
$|q - Q| \le \tfrac12 \operatorname{ulp}(Q) + 2^{-47} \operatorname{ulp}(Q)$;
if $z$ crosses the power of two above $Q$, $q$ is that power and
$|q - Q| \le |z - Q|$; below, the spacing halves. Every case is within
$0.5 + 2^{-47}$ ULP.

## Binary64 slow path, finite operands, nonzero denominator

`scaled_double_word` returns $N = (h + l) 2^E$. If one product is below
$2^{-598}$ of the other (exponent gap above 600), the smaller is dropped and
the larger, with factors scaled to $[1, 2)$, is returned as an exact double
word: the relative error $2^{-597}$ is far below $u^2$. Otherwise both
products are scaled as in `product.md`, so the larger lies in $[1, 4)$, the
smaller in $[2^{-600}, 4)$ with exact factors, and the double-word sum above
runs with every intermediate value a nonzero multiple of at least $2^{-710}$
or zero: $|\eta| \le 3.2u^2$. An exactly zero numerator returns its signed
zero.

$D$ is computed the same way from $c \cdot c + d \cdot d$. The scaled quotient
lies in $[2^{-713}, 8]$, the division step above applies via `ExtremeQuotient`
(`Fma` or `Dekker`, bounded by the `Dekker` worst case), and `scale` by
$E_N - E_D$ is exact for normal results. For a subnormal result the
second rounding adds half a subnormal ulp to an error of at most
$(0.5 + 2^{-47})\operatorname{ulp}(Q') 2^{E}$ for the exact scaled quotient
$Q' = Q 2^{-E}$, where $\operatorname{ulp}(Q') 2^E \le \tfrac12$ subnormal
ulp:

$$
0.5 + \tfrac12(0.5 + 2^{-47}) = 0.75 + 2^{-48}\text{ subnormal ulps.}
$$

## Special values

Infinite or NaN operands and a zero denominator take the textbook formula. When
both components are NaN, C11 Annex G (G.5.1, `_Cdivd`) recovers: a zero
denominator with a non-NaN numerator gives $\pm\infty \cdot$ numerator (sign of
$c$); an infinite numerator over a finite denominator gives infinities; a
finite numerator over an infinite denominator gives zeros.

## Binary32

Binary32 products are exact in binary64, so $N_{64} = \operatorname{RN_{53}}(N)$
and $D_{64} = \operatorname{RN_{53}}(D)$ are single roundings and
$q_{64} = \operatorname{RN_{53}}(N_{64}/D_{64})$ has relative error at most
$(1+u)^2/(1-u) - 1 \le 3.01u$. No binary64 overflow or underflow occurs
(products in $[2^{-298}, 2^{256}]$, quotients in $[2^{-555}, 2^{555}]$).
Narrowing as in `product.md` gives at most $0.5 + 3.01 \cdot 2^{-29} < 0.5 + 2^{-27}$
binary32 ULP, including binary32 subnormal results.

## Reciprocal

$1/(c + di) = c/D - (d/D)i$, the quotient with numerators $N_1 = c$ and
$N_2 = -d$. These are exact, so they enter the division step above as
$N_h + N_l$ with $N_l = 0$ and $\eta_N = 0$.

- **Binary64.** The fast path requires $c, d$ zero or in
  $[2^{-200}, 2^{200}]$, not both zero: hypothesis (R) of the quotient with
  $a = 1, b = 0$. Every other operand takes the quotient's slow path with
  $(a, b) = (1, 0)$. The bounds are those of the quotient.
- **Binary32.** $D_{64} = \operatorname{RN_{53}}(c^2 + d^2)$ (exact squares),
  $i = \operatorname{RN_{53}}(1/D_{64})$, and each component is
  $\operatorname{RN_{53}}(c i)$. The relative error is at most
  $(1+u)^2/(1-u) - 1 \le 3.01u$, and narrowing gives the quotient's bound.
  A zero, infinite, or NaN denominator takes the Annex G quotient with
  $(a, b) = (1, 0)$.

**Signs.** The exact components have the signs of $c$ and $-d$, since
$D > 0$. A nonzero computed component is within one ulp of a nonzero exact
value, so it already has that sign. The kernel copies the sign onto every
component, which fixes the zeros of exact and underflowing components and
orients the Annex G infinities and zeros as $\bar z/|z|^2$.
