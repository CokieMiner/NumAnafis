# Fused multiply-add

| Format | Bound |
|---|---|
| binary64 | 0.5 ULP (correctly rounded) |
| binary32 | 0.5 ULP (correctly rounded) |

`Fused::mul_add(x, y, z)` returns $\operatorname{RN}(xy + z)$, the exact
value rounded once to nearest, ties to even: the error is at most 0.5 ULP, with
the special values of IEEE 754-2019 §5.4.1 (fusedMultiplyAdd).

With `std` and a compile-time fused instruction (`+fma` on x86/x86-64,
`AArch64`, RISC-V `+f`/`+d`, LoongArch `+f`/`+d`, ARM `+vfp4` (`+fp64` for
binary64), PowerPC64, and s390x hard-float), `f32::mul_add` and `f64::mul_add`
emit that instruction directly; non-test `no_std` builds on the same targets
emit the same scalar instruction via `core::arch`. On x86/x86-64 builds with
`std` and without compile-time `+fma`, `Fused::mul_add` checks
`is_x86_feature_detected!("fma")` and calls either a single
`#[target_feature(enable = "fma")]` leaf (`mul_add_fma` / `mul_add_fma_f32`) or
the portable Boldo–Melquiond kernel below, never calling the platform `fma`;
`Fma` inside `#[target_feature(enable = "fma")]` dispatchers emits `f64::mul_add`
directly. Every other build (including `no_std` unit tests) runs the portable
kernels, with binary32 evaluating the odd-rounded binary64 sum inline.

Notation: $u = 2^{-p}$; $\operatorname{RN_p}$ rounds to nearest even in
precision $p$; $\operatorname{RO_p}$ rounds to odd: an exactly
representable value is kept, otherwise the neighbour with an odd last
significand bit is chosen.

## Binary32 via an odd-rounded binary64 sum

1. $P = xy$ in binary64 is exact: the significands have at most 24 bits, so
   the product has at most 48 bits, and its exponent lies in
   $[-298, 256]$, inside the binary64 normal range.
2. $s = \operatorname{RN_{53}}(P + z)$ and Knuth's TwoSum gives $e$ with
   $s + e = P + z$ exactly, for every finite pair without overflow
   (Knuth, TAOCP vol. 2, §4.2.2, Theorem B). No overflow occurs since
   $|P + z| < 2^{257}$. Every nonzero $P$, $z$, and $s$ is a multiple of
   $2^{-298}$, so no binary64 subnormal arises.
3. If $e = 0$, $s = P + z$. Otherwise $P + z$ lies strictly between $s$
   and its neighbour in the direction of $e$. These two neighbours have
   consecutive significands, so exactly one is odd. When $s$ is even the
   kernel steps the word by one toward $e$ (adding one to the magnitude bits
   when $s$ and $e$ have the same sign, subtracting one otherwise; stepping
   down from a power of two reaches the largest value of the binade below,
   which is the lower neighbour). The result is $o = \operatorname{RO_{53}}(P + z)$.
4. Boldo and Melquiond, *Emulation of FMA and correctly rounded sums: proved
   algorithms using rounding to odd*, IEEE Trans. Computers 57(4), 2008,
   Theorem 1: for $q \ge 2$ and $p \ge q + 2$,
   $\operatorname{RN_q}(\operatorname{RO_p}(t)) = \operatorname{RN_q}(t)$ for
   every real $t$. With $p = 53 \ge 24 + 2$, the narrowing cast, which rounds
   to nearest even, returns $\operatorname{RN_{24}}(xy + z)$. In the binary32
   subnormal range the binary32 grid is coarser still, so the condition holds
   there too, and overflow to infinity follows from the rounded value.

Special values: an infinite or NaN operand makes $s$ nonfinite, which is
returned unchanged and narrowed; binary64 arithmetic then reproduces the
binary32 rules ($\infty \cdot 0$ and $\infty - \infty$ give NaN). An exact
zero $P + z$ is a sum of opposite zeros or an exact cancellation and gets
the IEEE sign, because $s$ is that same binary64 sum.

## Binary64 via Dekker and round-to-odd

For $|x|, |y| \in [2^{-450}, 2^{450})$ and $|z| \in [2^{-900}, 2^{900})$:

1. $(p, p_e) = \operatorname{TwoProd}(x, y)$ by Dekker's splitting (`multiplier.md`)
   is exact, with $|p| \in [2^{-900}, 2^{900}]$ and every nonzero $p_e \ge 2^{-954}$;
   neither the splitting factor $(2^{27} + 1)$ nor any product overflows or underflows.
2. $(s, s_e) = \operatorname{TwoSum}(p, z)$ and $(t, t_e) = \operatorname{TwoSum}(s_e, p_e)$
   are exact, with $x y + z = s + t + t_e$ and every nonzero intermediate normal
   ($\ge 2^{-954}$ and $< 2^{902}$).
3. If $s_e = 0$ (which includes every cancellation where $p$ and $z$ have opposite
   signs and $1/2 \le |p/z| \le 2$, by Sterbenz's lemma), then $t = p_e$, $t_e = 0$,
   and $s + t = \operatorname{RN_{53}}(x y + z)$ directly (with exact cancellation
   producing $+0$).
4. Otherwise $s_e \ne 0$, so $|p| \le 2|s|$, giving $|s_e| \le \tfrac12\operatorname{ulp}(s)$,
   $|p_e| \le \tfrac12\operatorname{ulp}(p) \le \operatorname{ulp}(s)$, and
   $|s_e + p_e| \le \tfrac32\operatorname{ulp}(s)$. Forming $o = \operatorname{RO_{53}}(t + t_e)$
   by stepping an even $t$ by one ulp toward nonzero $t_e$ preserves the ordering
   against every half-ulp midpoint of $s$, so $\operatorname{RN_{53}}(s + o) = \operatorname{RN_{53}}(x y + z)$
   (Boldo and Melquiond 2008, Theorem 3).

## Binary64 cold path by integer alignment

Special operands are separated first:

- a NaN, or an infinite factor: $x \cdot y + z$ with IEEE arithmetic gives
  the fusedMultiplyAdd result (a finite nonzero factor times infinity is an
  exact infinity, and $\infty \cdot 0$ is NaN);
- an infinite addend with finite factors: the exact product is finite, so the
  result is $z$;
- a zero factor: the exact product is a signed zero, and $0 + z$ in IEEE
  arithmetic is exact with the fusedMultiplyAdd zero sign;
- a zero addend: $\operatorname{RN}(xy + 0) = \operatorname{RN}(xy)$, which
  IEEE multiplication returns, including its sign on underflow.

The remaining operands are finite and nonzero. `Scaled::product(x, y)` and
`Scaled::float(z)` are exact terms with magnitudes below $2^{106}$, so
their `add` meets its hypotheses (`scaled.md`: the larger is exact, and a
plain smaller term is truncated only when below $2^{-17}$ of it). `round`
returns $\operatorname{RN}(xy + z)$, with an exact cancellation giving
$+0$, the round-to-nearest sign, and overflow giving the signed infinity.
