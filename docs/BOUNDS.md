# Proved error bounds

Every native kernel has a proved error bound over its whole domain, in ULP of
the exact result (with the upper binade at powers of two, and the subnormal
grid for subnormal results). Each bound is proved in the `.md` file beside its
kernel under `src/functions/logic/`, and checked against MPFR, MPC, and Arb by
`tools/ulp` (`cargo run --release -p num_anafis_ulp`). Exact and IEEE scalar
operations (`heaviside`, `max`, `min`, `clamp`, `modulo`, `rem`) are
implemented directly; special functions not listed below have no proved kernel
and return NaN.

- **Contents:** [Arithmetic, norms, and roots](#arithmetic-norms-and-roots) ·
  [Circular and inverse circular](#circular-and-inverse-circular) ·
  [Exponential and hyperbolic](#exponential-and-hyperbolic) ·
  [Logarithms and powers](#logarithms-and-powers) ·
  [Error functions](#error-functions) ·
  [Eulerian functions](#eulerian-functions) ·
  [Zeta functions](#zeta-functions) ·
  [Elliptic integrals](#elliptic-integrals) ·
  [Lambert W](#lambert-w) ·
  [Orthogonal polynomials](#orthogonal-polynomials) ·
  [Rounding](#rounding)
- **Formats:** `Narrow` is `f32` / `Complex<f32>` (including binary32
  subnormals); `Wide` is `f64` / `Complex<f64>`. In the `Wide subnormal`
  column, `same` means the `Wide` bound holds in the binary64 subnormal range
  as well, `none` means no nonzero finite result is subnormal in binary64, and
  `—` means the subnormal regime is not applicable (results in that scope never
  fall in the subnormal range or overflow). In parity tables, `—` marks
  functions that are neither even nor odd. For reflected polygamma rows,
  $g = x - \operatorname{round}(x) \in [-1/2, 1/2]$ is the signed distance to
  the nearest integer.
- **Complex and mixed bounds:** Complex bounds are per component. Where a
  component cancels on a curve of operands, the bound is mixed:
  `0.5 + 2^-k ULP(S)` stands for half an ULP of the result plus $2^{-k}$ ULP of
  the stated magnitude $S$ of its cancelling terms.
- **Hardware:** FMA hardware means x86-64 CPUs with FMA (detected at run time)
  and AArch64.

---

## Arithmetic, norms, and roots

| Operation | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `abs`, `signum` | real | `0` | `0` | same | exact |
| `recip` | real | `0.5` | `0.5` | same | IEEE 754 division |
| `mul_add` | real | `0.5` | `0.5` | same | `fused.md` |
| `sqrt` | real | `0.5` | `0.5` | same | `root.md` |
| `rsqrt` | real | `< 0.854` | `< 0.854` | same | `root.md` |
| `hypot` | real | `0.5 + 2^-28` | `0.5 + 2^-49` | `0.5` | `norm.md` |
| `cbrt` | real | `0.5 + 2^-26` | `0.5 + 2^-46` | same | `cbrt.md` |
| `*` | complex | `0.5 + 2^-29` | `1.5` (FMA) / `< 2` (no FMA) | `1.25` | `product.md` |
| `/`, `recip` | complex | `0.5 + 2^-27` | `0.5 + 2^-47` | `0.75 + 2^-48` | `quotient.md` |
| `mul_add` | complex | `0.5 + 2^-28` | `0.5 + 2^-33` | `0.5` | `complex_fused.md` |
| `abs` | complex | `0.5 + 2^-28` | `0.5 + 2^-49` | `0.5` | `norm.md` |
| `signum`, `sqrt` | complex | `0.5 + 2^-27` | `0.5 + 2^-47` | `0.75 + 2^-48` | `norm.md` |
| `rsqrt` | complex | `0.5 + 2^-26` | `0.5 + 2^-46` | `0.75 + 2^-47` | `norm.md` |
| `hypot` | complex | `0.5 + 2^-25` | `0.5 + 2^-37` | `0.75 + 2^-47` | `complex_hypot.md` |
| `cbrt` | complex | `0.5 + 2^-22` | `0.5 + 2^-38` | `0.75 + 2^-46` | `cbrt.md` |

### Real notes

- `mul_add` is IEEE 754-2019 `fusedMultiplyAdd`, `recip` is IEEE $1/x$, `abs`
  is exact, and `signum` returns zeros and NaN unchanged and $\pm 1$ otherwise.
- `sqrt` is IEEE `squareRoot` ($\sqrt{-0} = -0$, NaN below 0); `rsqrt` is IEEE
  `rSqrt` ($\pm\infty$ at $\pm 0$, $+0$ at $+\infty$, NaN below 0), proved below
  $0.5 + \frac{1}{2\sqrt{2}} < 0.854$ ULP.
- `hypot` returns $+\infty$ when either operand is infinite (even with NaN),
  NaN for another NaN, $+0$ for two zeros, and $+\infty$ on overflow.
- `cbrt` is odd and returns zeros, infinities, and NaN unchanged; no result
  overflows or is subnormal.

### Complex notes

- **Operators and `mul_add`:** Exact zero components of `*`, `/`, and `mul_add`
  take the IEEE sign of the textbook sum of signed terms; `recip` takes the
  signs of $\bar z/|z|^2$, zeros included. Infinite and NaN operands of `*` and
  `/` follow C11 Annex G (G.5.1). Complex `mul_add` with finite factors returns
  an infinite or NaN addend component unchanged while keeping the bound on the
  other; infinite or NaN factors give the product plus the addend.
- **Norms and roots:** `abs` is real `hypot` of the components. `signum` is
  $z/|z|$: zeros stay unchanged, NaN gives NaN, one infinite component gives
  $\pm 1$ on its axis with a zero signed as the other component, and two give
  $(\pm 1 \pm i)/\sqrt 2$. `sqrt` follows C11 Annex G (G.6.4.2), commutes with
  conjugation, and gives $+0 \pm i0$ at zeros; `rsqrt` is the Annex G
  reciprocal of `sqrt`.
- **Complex `hypot`:** Principal root of $z^2 + w^2$. On the real axis it is
  real `hypot` with an imaginary zero signed as the IEEE sum of the zeros $ab$
  and $cd$ ($z = a + ib$, $w = c + id$); at the branch points $w = \pm iz$ it
  is $+0 \pm i0$ with the sign of $\operatorname{RN}(ab) + \operatorname{RN}(cd)$;
  with an infinite or NaN component it is $\sqrt{z \cdot z + w \cdot w}$ using
  complex `*` and `sqrt`.
- **Complex `cbrt`:** Principal root off the real axis with argument in
  $(-\pi/3, \pi/3)$, commuting with conjugation:

  | Operand $a + ib$ | Result $(\operatorname{Re}, \operatorname{Im})$ |
  |---|---|
  | $b = \pm 0$ (any $a$, NaN included) | $(\sqrt[3]{a}, b)$ via real `cbrt` (real root for $a < 0$) |
  | $\vert b\vert = \infty$ (even if $a$ is NaN) | $(+\infty, b)$ |
  | $a = +\infty$, finite $b \ne 0$ | $(+\infty, \pm 0)$ with the sign of $b$ |
  | $a = -\infty$, finite $b \ne 0$ | $(+\infty, \pm\infty)$ with the sign of $b$ |
  | $\vert a\vert = \infty$, $b$ NaN | $(+\infty, \mathrm{NaN})$ |
  | Any other NaN component | $(\mathrm{NaN}, \mathrm{NaN})$ |

---

## Circular and inverse circular

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `sin`, `cos`, `sin_cos`, `sec`, `csc` | real | `0.5 + 2^-21` | `0.5 + 2^-7` | same | `sine.md` |
| `tan`, `cot` | real | `0.5 + 2^-20` | `0.5 + 2^-6` | same | `sine.md` |
| `sinc` | real | `0.5 + 2^-21` | `0.5 + 2^-7` | `0.75 + 2^-8` | `sine.md` |
| `sin_pi`, `cos_pi` | real | `0.5 + 2^-21` | `0.5 + 2^-7` | `0.75 + 2^-52` | `sine.md` |
| `atan`, `acot` | real | `0.5 + 2^-20` | `0.5 + 2^-9` | same | `arctangent.md` |
| `atan2` | real | `0.5 + 2^-20` | `0.5 + 2^-8` | same | `arctangent.md` |
| `asin`, `acos`, `acsc`, `asec` | real | `0.5 + 2^-29` | `0.5 + 2^-10` | same | `arcsine.md` |
| `sin`, `cos` | complex | `0.5 + 2^-20` | `0.5 + 2^-5` | `0.75 + 2^-6` | `complex_hyperbolic.md` |
| `sin_pi`, `cos_pi` | complex | `0.5 + 2^-19` | `0.5 + 2^-4` | `0.75 + 2^-6` | `complex_hyperbolic.md` |
| `tan`, `cot`, `sec`, `csc` | complex | `0.5 + 2^-19` | `0.5 + 2^-5` | `0.75 + 2^-6` | `tangent.md` |
| `sinc` | complex, disk | `0.5 + 2^-21` | `0.5 + 2^-7` | `0.75 + 2^-8` | `complex_sinc.md` |
| `sinc` | complex, outside | `0.5 + 2^-19 ULP(S)` | `0.5 + 2^-6 ULP(S)` | same | `complex_sinc.md` |
| `atan`, `acot` | complex, Re | `0.5 + 2^-20` | `0.5 + 2^-8` | same | `complex_area_tangent.md` |
| `atan`, `acot` | complex, Im | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `complex_area_tangent.md` |
| `atan2` | complex, Re | `0.5 + 2^-20` | `0.5 + 2^-8` | same | `complex_bearing.md` |
| `atan2` | complex, Im | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `complex_bearing.md` |
| `asin`, `acos`, `acsc`, `asec` | complex, Re | `0.5 + 2^-20` | `0.5 + 2^-8` | same | `complex_area_sine.md` |
| `asin`, `acos`, `acsc`, `asec` | complex, Im | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `complex_area_sine.md` |

### Real notes

- Every finite argument is reduced accurately enough for the bound, including
  binary64 values closest to multiples of $\pi/2$ (`reduction.md`). NaN and
  infinities give NaN, except $\operatorname{sinc}(\pm\infty) = +0$.
- `cot` and `csc` give $\pm\infty$ at $\pm 0$; `sin_pi` gives $\pm 0$ at
  integers (keeping the sign of the argument); `cos_pi` gives $+0$ at
  half-integers; `sin_cos` returns `sin` and `cos`.
- `atan` and `acot` are odd with $\arctan(\pm\infty) = \pm\pi/2$ and
  $\operatorname{arccot}(\pm 0) = \pm\pi/2$; `atan2` follows C11 Annex F
  (F.10.1.4).
- `asin` and `acos` return NaN outside $[-1, 1]$ (`asin` keeps $\pm 0$); `acsc`
  and `asec` return NaN inside $(-1, 1)$; at $\pm 1$ they give $\pm\pi/2$,
  $+0$, or $\pi$.

### Complex notes

- **Circular:** `sin`, `cos`, `tan`, `cot`, `sec`, and `csc` are $-i\sinh(iz)$,
  $\cosh(iz)$, $-i\tanh(iz)$, $i\coth(iz)$, $\operatorname{sech}(iz)$, and
  $i\operatorname{csch}(iz)$, inheriting the Annex G and overflow rules of the
  hyperbolic functions. `sin_pi` and `cos_pi` are $\sin(\pi z)$ and
  $\cos(\pi z)$: exact zero factors $\sin(\pi a)$ at integers and $\cos(\pi a)$
  at half-integers yield zeros signed as the product of signs, even against an
  infinite factor.
- **Complex `sinc`:** $\sin z/z$ ($\operatorname{sinc} 0 = 1$), even and
  commuting with conjugation; real `sinc` bit for bit on the real axis, with
  imaginary zero signed as $-ab$; complex `/` of $\sin z$ by $z$ at infinite or
  NaN components. Inside the disk $\operatorname{RN}(a^2) + \operatorname{RN}(b^2) \le 1$
  the bound is relative; outside it each component vanishes on curves
  ($a \approx k\pi$ or $\tan a \approx a$) and the bound is mixed with $S$ the
  sum of magnitudes of the two terms of $\bar z\sin z/|z|^2$. Components
  overflow when the computed value (within $2^{-57}S$) reaches the threshold;
  for $|b| \ge 2800$ they are infinite when the bracket exceeds $2^{-51}$ of
  its terms and NaN otherwise.
- **Complex `atan`, `acot`, and `atan2`:** `atan` and `acot` are
  $-i\operatorname{atanh}(iz)$ and $i\operatorname{acoth}(iz)$, matching the
  real functions on the axes bit for bit. `atan2(y, x)` is
  $-i\operatorname{Log}((x + iy)/\sqrt{x^2 + y^2})$ (giving $\arctan y$ at
  $x = 1$): real `atan2` bit for bit on the real axis with imaginary zero equal
  to the IEEE difference of $ad$ and $bc$ ($x = a + ib$, $y = c + id$);
  $\mathrm{NaN} \pm i\infty$ at the branch points $x \pm iy = 0$; NaN for other
  infinite or NaN components; principal values on the cuts; zero real part
  $+0$ and zero imaginary part $+0$ (or the IEEE difference of $ad$ and $bc$
  when both are zero).
- **Complex `asin`, `acos`, `acsc`, `asec`:** Cuts $|x| \ge 1$ on the real axis
  (taking the side of the sign of $y$); follow C11 Annex G (G.6.1.1,
  $\arcsin z = -i\operatorname{asinh}(iz)$), with NaN imaginary part signing an
  open infinite part as $+0$ would. `acsc` and `asec` evaluate at $1/z$
  ($1/z = \pm 0 \mp i0$ at infinities, $\pm\infty \mp i\infty$ at
  $\pm 0 \pm i0$). On the axes all four match the real functions bit for bit.

---

## Exponential and hyperbolic

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `exp`, `exp2`, `exp10` | real | `0.5 + 2^-18` | `0.5 + 2^-6` | `0.75 + 2^-7` | `exp.md` |
| `exp_m1` | real | `0.5 + 2^-20` | `0.5 + 2^-6` | same | `exp.md` |
| `sinh`, `sinh_cosh` | real | `0.5 + 2^-21` | `0.5 + 2^-12` | same | `sinh.md` |
| `csch` | real | `0.5 + 2^-21` | `0.5 + 2^-12` | `0.75 + 2^-13` | `sinh.md` |
| `cosh` | real | `0.5 + 2^-21` | `0.5 + 2^-14` | same | `sinh.md` |
| `sech` | real | `0.5 + 2^-21` | `0.5 + 2^-14` | `0.75 + 2^-15` | `sinh.md` |
| `tanh` | real | `0.5 + 2^-20` | `0.5 + 2^-12` | same | `sinh.md` |
| `coth` | real | `0.5 + 2^-20` | `0.5 + 2^-11` | same | `sinh.md` |
| `asinh`, `acsch` | real | `0.5 + 2^-19` | `0.5 + 2^-8` | same | `area_sine.md` |
| `acosh` | real | `0.5 + 2^-17` | `0.5 + 2^-8` | same | `area_sine.md` |
| `asech` | real | `0.5 + 2^-16` | `0.5 + 2^-8` | same | `area_sine.md` |
| `atanh`, `acoth` | real | `0.5 + 2^-29` | `0.5 + 2^-8` | same | `area_tangent.md` |
| `exp`, `exp2` | complex | `0.5 + 2^-17` | `0.5 + 2^-5` | `0.75 + 2^-6` | `complex.md` |
| `exp10` | complex | `0.5 + 2^-17` | `0.5 + 2^-4` | `0.75 + 2^-5` | `complex.md` |
| `exp_m1` | complex, Re | `0.5 + 2^-19 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | `minus_one.md` |
| `exp_m1` | complex, Im | `0.5 + 2^-20` | `0.5 + 2^-5` | `0.75 + 2^-6` | `minus_one.md` |
| `sinh`, `cosh` | complex | `0.5 + 2^-20` | `0.5 + 2^-5` | `0.75 + 2^-6` | `complex_hyperbolic.md` |
| `tanh`, `coth`, `sech`, `csch` | complex | `0.5 + 2^-19` | `0.5 + 2^-5` | `0.75 + 2^-6` | `tangent.md` |
| `asinh`, `acosh`, `acsch`, `asech` | complex, Re | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `complex_area_sine.md` |
| `asinh`, `acosh`, `acsch`, `asech` | complex, Im | `0.5 + 2^-20` | `0.5 + 2^-8` | same | `complex_area_sine.md` |
| `atanh`, `acoth` | complex, Re | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `complex_area_tangent.md` |
| `atanh`, `acoth` | complex, Im | `0.5 + 2^-20` | `0.5 + 2^-8` | same | `complex_area_tangent.md` |

### Real notes

- **Exponentials:** Overflow to $+\infty$ exactly when the exact value reaches
  the overflow threshold; $+0$ (`exp_m1`: $-1$) at $-\infty$; `exp_m1` keeps
  signed zeros.
- **Hyperbolic:** Overflow at the exact threshold. At $\pm\infty$: `tanh` and
  `coth` give $\pm 1$, `sech` $+0$, `csch` $\pm 0$. At $\pm 0$: `coth` and
  `csch` give $\pm\infty$, `sinh` and `tanh` keep the zero. `sinh_cosh` returns
  `sinh` and `cosh`.
- **Inverse hyperbolic:** `asinh` and `acsch` are odd (`asinh` keeps $\pm 0$
  and $\pm\infty$; `acsch` gives $\pm\infty$ at $\pm 0$ and $\pm 0$ at
  $\pm\infty$). `acosh` is NaN below 1 and $+0$ at 1. `asech` is
  $\operatorname{acosh}(1/x)$ ($+\infty$ at $+0$, $+0$ at 1, NaN above 1 and
  below 0 including $-0$). `atanh` and `acoth` are odd and $\pm\infty$ at
  $\pm 1$; `atanh` keeps $\pm 0$ and is NaN for $|x| > 1$; `acoth` is $\pm 0$
  at $\pm\infty$ and NaN for $|x| < 1$.

### Complex notes

- **Exponentials:** `exp` follows C11 Annex G (G.6.3.1) with
  $e^{\bar z} = \overline{e^z}$, returning $+0 \pm i0$ (sign of $y$) at
  $-\infty + iy$ with infinite or NaN $y$. `exp2` and `exp10` are $e^{z\ln 2}$
  and $e^{z\ln 10}$ with unrounded $y\ln\beta$ reduction. A component overflows
  exactly when its computed value — within a relative $2^{-52.9}$
  (`Complex<f64>`) or $2^{-41.9}$ (`Complex<f32>`) of the exact one — reaches
  the threshold.
- **Complex `exp_m1`:** $e^z - 1$ with the special values of `exp` less 1 in
  the real part and real `exp_m1` on the real axis. Its real part
  $(e^a - 1)\cos b - 2\sin^2(b/2)$ cancels on $e^a\cos b = 1$ (only for $a > 0$
  with $\cos b > 0$), with mixed magnitude
  $S = |(e^a - 1)\cos b| + 2\sin^2(b/2)$.
- **Hyperbolic:** `sinh`, `cosh`, and `tanh` follow C11 Annex G (G.6.2.5,
  G.6.2.4, G.6.2.6) with parity and conjugation symmetry. Where Annex G leaves
  a sign open: `sinh` keeps the zero or infinite real part; `cosh` gives
  $+\infty$ and an imaginary zero signed as the product of component signs;
  `tanh` gives $\pm 1 \pm i0$ (sign of $y$) at infinite real part and infinite
  or NaN imaginary part. `coth`, `sech`, and `csch` are the reciprocals at
  infinite/NaN components, except `sech` and `csch` at infinite real part and
  infinite/NaN imaginary part take zeros signed as their numerators
  $-\sinh a\sin b$, $\sinh a$, and $-\sin b$. Only `coth` and `csch` near zero
  overflow (within a relative $2^{-57}$ for `f64` or $2^{-43}$ for `f32` of the
  threshold).
- **Inverse hyperbolic:** `asinh` (cuts $|y| \ge 1$ on the imaginary axis),
  `acosh` (cut $x < 1$ on the real axis), and `atanh` (cuts $|x| \ge 1$ on the
  real axis) take the side of the sign of the zero and follow C11 Annex G
  (G.6.2.1–G.6.2.3), with a NaN imaginary part signing open infinite parts of
  `asinh`/`acosh` as $+0$ would. `acsch`, `asech`, and `acoth` evaluate at
  $1/z$ (`acoth` has cut $[-1, 1]$, $\pm 0 \mp i0$ at infinities,
  $\pm 0 \mp i\pi/2$ at $\pm 0 \pm i0$). All six match their real kernels bit
  for bit on the axes.

---

## Logarithms and powers

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `ln` | real | `0.5 + 2^-19` | `0.5 + 2^-7` | same | `log.md` |
| `log2`, `log10` | real | `0.5 + 2^-19` | `0.5 + 2^-6` | same | `log.md` |
| `ln_1p` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `log.md` |
| `log` | real | `0.5 + 2^-18` | `0.5 + 2^-6` | same | `log.md` |
| `pow` | real | `0.5 + 2^-17` | `0.5 + 2^-5` | `0.75 + 2^-6` | `pow.md` |
| `ln`, `ln_1p` | complex, Re | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `logarithm/complex.md`, `complex_binary32.md` |
| `log2`, `log10` | complex, Re | `0.5 + 2^-18` | `0.5 + 2^-6` | same | `logarithm/complex.md`, `complex_binary32.md` |
| `ln`, `log2`, `log10`, `ln_1p` | complex, Im | `0.5 + 2^-20` | `0.5 + 2^-8` | same | `logarithm/complex.md`, `complex_binary32.md` |
| `log` | complex, zero part | `0.5 + 2^-16` | `0.5 + 2^-5` | same | `complex_base.md`, `complex_binary32.md` |
| `log` | complex, general | `0.5 + 2^-15 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | `complex_base.md`, `complex_binary32.md` |
| `pow` | complex, axis & real $w$ | `0.5 + 2^-28` | `0.5 + 2^-4` | `0.75 + 2^-5` | `complex_power.md` |
| `pow` | complex, general | `0.5 + 2^-16 ULP(S)` | `0.5 + 2^-4 ULP(S)` | `0.75 + 2^-4 ULP(S)` | `complex_power.md`, `complex_power_wide.md`, `complex_power_fixed.md` |

### Real notes

- **Logarithms:** $-\infty$ at $\pm 0$, NaN below 0, $+\infty$ at $+\infty$;
  exact whenever the mathematical logarithm is representable
  ($\ln 1 = +0$, $\log_2 2^k = k$, $\log_{10} 10^n = n$). `ln_1p` keeps $\pm 0$,
  gives $-\infty$ at $-1$, and NaN below $-1$. `log(x, b)` is $\ln x/\ln b$
  (IEEE quotient where either logarithm is infinite, NaN, or zero).
- **Real `pow`:** Follows IEEE 754-2019 `pow`: $x^{\pm 0} = 1$ and $1^y = 1$
  even for NaN; negative finite $x$ requires an integer $y$. Pre-rounding value
  is within a relative $2^{-58}$ (`f32`: $2^{-41}$) of $x^y$, so overflow
  occurs when the exact value is within that distance of the threshold or above
  it; the ULP bound of the table excludes that band (`pow.md`).

### Complex notes

- **Logarithms (`ln`, `log2`, `log10`, `ln_1p`):** `ln` follows C11 Annex G
  (G.6.3.2) and commutes with conjugation; imaginary part is
  $\operatorname{atan2}(y, x)$ (F.10.1.4), so the cut $x < 0$ takes the sign of
  $y$; real part is $+\infty$ if either component is infinite (even with NaN),
  NaN for another NaN, $-\infty$ at $\pm 0 \pm i0$, exact real logarithm on the
  axes, and $+0$ when $|z| = 1$ exactly. `log2` and `log10` divide `ln` by
  $\ln 2$ and $\ln 10$; `ln_1p` is $\ln(1 + z)$ (real `ln_1p` bit for bit on
  the real axis for $x > -1/2$, keeping $\pm 0$).
- **Complex `log(z, b)`:** $\ln z/\ln b$ (complex `/` of the `ln` values at
  zero, infinite, or NaN components or $b = 1$). With $\ln z = \lambda + i\theta$
  and $\ln b = \mu + i\phi$, the mixed magnitudes are
  $S_{\mathrm{re}} = (|\lambda\mu| + |\theta\phi|)/|\ln b|^2$ and
  $S_{\mathrm{im}} = (|\theta\mu| + |\lambda\phi|)/|\ln b|^2$ (exact $1 + i0$
  at $z = b$). Where any part of $\ln z$ or $\ln b$ is zero (positive real
  base, $z > 0$, or $|z| = 1$ or $|b| = 1$), the bound is relative.
  `Complex<f32>` divides binary64 values of the binary32 logarithms; vanishing
  numerators take the IEEE sign on computed parts; overflow threshold accuracy
  is $2^{-57}S$.
- **Complex `pow(z, w)`:** $z^w = e^{w\ln z} = e^A(\cos B + i\sin B)$ with
  $w = c + id$, $A = c\lambda - d\theta$, $B = c\theta + d\lambda$, and mixed
  magnitude $S = |z^w|$ (ULP($S$) without upper exponent cap); commutes with
  conjugation bit for bit ($\bar z^{\bar w} = \overline{z^w}$).
  - *Axes with real $w$:* $|z|^c(\cos\pi cq + i\sin\pi cq)$ reduced in exact
    half turns with relative bound: $(-1)^{1/2} = +0 + i$, $i^2 = -1 + i0$.
  - *Diagonals:* reduced in exact quarter turns with $+0$ for exact zeros:
    $(1 + i)^2 = +0 + 2i$.
  - *Huge exponents:* when $|c\lambda| + |d\theta|$ or
    $|c\theta'| + |d\lambda|$ exceeds $2^{36}$, $\ln z/\pi$ is evaluated in
    fixed point to $2^{-1205}$ and $B$ is reduced modulo $2\pi$ exactly.
  - *Special values:* $w = 0$ and $z = 1$ give $1$ even for NaN; otherwise
    complex `exp` of $w\ln z$ with exact zero times infinity taken as zero
    ($0^2 = +0 + i0$, $0^{-1} = +\infty - i0$, $0^i = \mathrm{NaN}$,
    $2^\infty = +\infty + i0$). The table's binary64 bounds exclude the
    overflow bands of `complex_power.md` (within $2^{-57}S$, or relative
    $2^{-57}$ on an axis with real $w$, of the threshold).

---

## Error functions

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `erf` | real | `0.5 + 2^-21` | `0.5 + 2^-7` | same | `erf.md` |
| `erfc` | real | `0.5 + 2^-17` | `0.5 + 2^-5` | same | `erf.md` |
| `erfcx` | real | `0.5 + 2^-17` | `0.5 + 2^-5.75` | same | `erf.md` |
| `erfi` | real | `0.5 + 2^-16` | `0.5 + 2^-4` | same | `dawson.md` |
| `dawson` | real | `0.5 + 2^-14` | `0.5 + 2^-6` | same | `dawson.md` |
| `faddeeva` | real | `0` | `0` | same | exact ($1$ at $\pm 0$, NaN elsewhere) |
| `faddeeva` | complex, $y \ge 0$ | `0.5 + 2^-13` | `0.5 + 2^-4` | same | `faddeeva.md`, `faddeeva_series.md`, `faddeeva_narrow.md`, `complex_error.md` |
| `faddeeva` | complex, $y < 0$ | `0.5 + 2^-13 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | `faddeeva_wide.md`, `faddeeva_narrow.md`, `complex_error.md` |
| `erfcx` | complex, $x \ge 0$ | `0.5 + 2^-13` | `0.5 + 2^-4` | same | `faddeeva.md`, `faddeeva_series.md`, `faddeeva_narrow.md`, `complex_error.md` |
| `erfcx` | complex, $x < 0$ | `0.5 + 2^-13 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | `faddeeva_wide.md`, `faddeeva_narrow.md`, `complex_error.md` |
| `dawson` | complex, $\vert y\vert \le 1/2$ off $[1/4, 5/4]$ (and Re on it) | `0.5 + 2^-14` | `0.5 + 2^-5` | same | `faddeeva.md`, `faddeeva_series.md`, `faddeeva_narrow.md`, `complex_error.md` |
| `dawson` | complex, elsewhere | `0.5 + 2^-13 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | `faddeeva_wide.md`, `faddeeva_narrow.md`, `complex_error.md` |
| `erf`, `erfc`, `erfi` | complex, off axes | `0.5 + 2^-13 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | `faddeeva_wide.md`, `faddeeva_narrow.md`, `complex_error.md` |

### Real special values

| Function | Parity | At $\pm 0$ | At $+\infty$ | At $-\infty$ |
|---|---|---|---|---|
| `erf` | odd | $\pm 0$ | $+1$ | $-1$ |
| `erfc` | — | $1$ | $+0$ | $2$ |
| `erfcx` | — | $1$ | $+0$ | $+\infty$ |
| `erfi` | odd | $\pm 0$ | $+\infty$ | $-\infty$ |
| `dawson` | odd | $\pm 0$ | $+0$ | $-0$ |
| `faddeeva` | — | $1$ | NaN | NaN |

- Saturation, underflow, and overflow thresholds in both formats round on the
  same side as the exact values.
- Real `faddeeva` is NaN for all $x \ne 0$, since
  $w(x) = e^{-x^2} + \tfrac{2i}{\sqrt\pi}D(x)$ is real only at zero.

### Complex symmetries, special values, and mixed bounds

- **Symmetries (bit for bit):** $w(-\bar z) = \overline{w(z)}$,
  $\operatorname{erfcx} z = w(iz)$, $\operatorname{erfi} z = -i\operatorname{erf}(iz)$,
  `dawson` and `erf` are odd, and `dawson`, `erf`, and `erfc` commute with
  conjugation. `Complex<f32>` widens the operand, evaluates the binary64
  compositions with single-word series (`faddeeva_narrow.md`), and narrows
  each component once.
- **Special values:** Any NaN component gives $(\mathrm{NaN}, \mathrm{NaN})$.
  On the axes where a component is an exact zero, the complex kernels match the
  real kernels bit for bit; off-axis infinities take their limits or NaN where
  $e^{-z^2}$ has no limit:

  | Function | Real axis ($x \pm i0$) | Imaginary axis ($\pm 0 + iy$) | Infinite off-axis |
  |---|---|---|---|
  | `faddeeva` ($w$) | $e^{-x^2} + i\tfrac{2}{\sqrt\pi}D(x)$ | $\operatorname{erfcx} y \pm i0$ | $0$ ($y \ge 0$ or $\vert x\vert = \infty$, signs of $i/(\sqrt\pi z)$); NaN for $y = -\infty$ |
  | `erfcx` | $\operatorname{erfcx} x \mp i0$ | $w(-y + i0)$ | $w(iz)$ |
  | `dawson` ($D$) | $D(x) \pm i0$ | $\pm 0 + i\operatorname{Im} D(iy)$ ($\pm 0 + i(\pm\infty)$ at $\pm\infty$) | $0$ ($\vert x\vert = \infty$, signs of $1/(2z)$); NaN for $\vert y\vert = \infty$ |
  | `erf` | $\operatorname{erf} x \pm i0$ | $\pm 0 + i\operatorname{erfi} y$ | $\pm 1 \pm i0$ ($x = \pm\infty$, sign of $y$); NaN for $\vert y\vert = \infty$ |
  | `erfc` | $\operatorname{erfc} x \mp i0$ | $1 - i\operatorname{erfi} y$ | $0$ or $2$ with $\mp i0$ ($x = \pm\infty$, sign of $-y$); NaN for $\vert y\vert = \infty$ |
  | `erfi` | $\operatorname{erfi} x \pm i0$ | $\pm 0 + i\operatorname{erf} y$ | $-i\operatorname{erf}(iz)$ |

- **Exact proof bounds and mixed magnitudes:** `complex_error.md` proves
  $0.5 + 2^{-4.76}$ ULP (relative for $w$ and $\operatorname{erfcx}$),
  $0.5 + 2^{-5.35}$ ULP (relative for $D$), and
  $0.5$ ULP $+ 2^{-4.19}$ ULP($S$) (mixed) in `Complex<f64>` (bounded by
  $2^{-4}$ and $2^{-5}$ above), and $0.5 + 2^{-13.41}$ ULP (relative),
  $0.5 + 2^{-14.76}$ ULP (relative for $D$), and $0.5$ ULP $+ 2^{-13.41}$
  ULP($S$) (mixed) in `Complex<f32>` (bounded by $2^{-13}$ and $2^{-14}$
  above). On each mixed component, $S$ is the
  sum of magnitudes of its cancelling terms plus the phase-reduction allowance
  $2^{-25}\min(1, 2|xy|)|e^{-z^2}||c|$ (`complex_error.md`).


---

## Eulerian functions

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `gamma` | real | `0.5 + 2^-15` | `0.5 + 2^-4.5` | `0.75 + 2^-5` | `gamma.md`, `gamma_reflection.md` |
| `lgamma` | real | `0.5 + 2^-13` | `0.5 + 2^-7` | same | `gamma.md`, `gamma_reflection.md` |
| `digamma` | real, $x \ge -1/4$ | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `polygamma.md` |
| `digamma` | real, $x < -1/4$ | `0.5 + 2^-17` | `0.5 + 2^-3` | — | `polygamma_reflection.md` |
| `trigamma` | real | `0.5 + 2^-19` | `0.5 + 2^-5.5` | same | `polygamma.md`, `polygamma_reflection.md` |
| `tetragamma` | real, $x \ge -1/4$ | `0.5 + 2^-16` | `0.5 + 2^-4` | same | `polygamma.md` |
| `tetragamma` | real, $x < -1/4$ | `0.5 + 2^-14` | `0.5 + 2^-2` | — | `polygamma_reflection.md` |
| `polygamma` | real, orders $0, 1, 2$ | as above | as above | same | `polygamma.md`, `polygamma_reflection.md` |
| `polygamma` | real, $n \ge 3$, $x \ge -1/4$ | `0.5 + 2^-13` | `0.5 + 2^-5` | same | `polygamma_higher.md`, `polygamma_higher_cold.md` |
| `polygamma` | real, odd $n \ge 3$, $x < -1/4$ | `0.5 + 2^-13` | `0.5 + 2^-5` | — | `polygamma_higher.md`, `polygamma_higher_reflection.md` |
| `polygamma` | real, even $4\le n\le34$, $x<-1/4$, $0<g<1/2$ | `0.5 + 2^-13` | `0.5 + 2^-5` | — | `polygamma_higher.md`, `polygamma_higher_reflection.md` |
| `polygamma` | real, even $4\le n\le34$, $x<-1/4$, $-1/2<g<0$ | `0.5 + 2^-10` | `0.5 + 2^-4` | — | `polygamma_higher.md`, `polygamma_higher_reflection.md` |
| `polygamma` | real, even $n\ge36$, $x<-1/4$ away from half-integers | `0.5 + 2^-13` | `0.5 + 2^-8` | — | `polygamma_higher.md`, `polygamma_higher_reflection.md` |
| `polygamma` | real, even $n\ge4$, negative half-integers | `0.5 + 2^-13` | `0.5 + 2^-5` | same | `polygamma_higher.md`, `polygamma_higher_cold.md` |
| `beta` | real | `0.5 + 2^-11` | `0.5 + 2^-3` | `0.75 + 2^-4` | `beta.md`, `beta_reflection.md` |
| `gamma` | complex, off axis | `0.5 + 2^-8 ULP(S)` | `0.5 + 2^-3 ULP(S)` | `0.75 + 2^-4 ULP(S)` | `complex_gamma.md`, `complex_gamma_series.md`, `complex_narrow.md` |
| `lgamma` | complex, off axis | `0.5 + 2^-9 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | `complex_gamma.md`, `complex_gamma_series.md`, `complex_narrow.md` |
| `digamma` | complex, off axis | `0.5 + 2^-16 ULP(S)` | `0.5 + 2^-6 ULP(S)` | same | `complex_polygamma.md`, `complex_polygamma_series.md`, `complex_narrow.md` |
| `trigamma` | complex, off axis | `0.5 + 2^-16 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | `complex_polygamma.md`, `complex_polygamma_series.md`, `complex_narrow.md` |
| `tetragamma` | complex, off axis | `0.5 + 2^-14 ULP(S)` | `0.5 + 2^-3 ULP(S)` | same | `complex_polygamma.md`, `complex_polygamma_series.md`, `complex_narrow.md` |
| `polygamma` | complex, orders $0, 1, 2$ | as above | as above | same | `complex_polygamma.md`, `complex_narrow.md` |
| `digamma`, `trigamma`, `tetragamma`, `polygamma` | complex, on the real axis | real bound | real bound | real subnormal bound | `polygamma.md`, `polygamma_higher.md` |
| `polygamma` | complex, $n \ge 3$, off axis, outside the overflow wedge below | `0.5 + 2^-6 ULP(S)` | `0.5 + 2^-3 ULP(S)` | `0.75 + 2^-4 ULP(S)` | `complex_polygamma_higher.md`, `complex_polygamma_higher_wide.md`, `complex_polygamma_higher_cold.md`, `complex_polygamma_fourier.md` |
| `trigamma`, `tetragamma` | complex, $x=1/2$, finite off axis; real component of trigamma, imaginary component of tetragamma | `0.5 + 2^-28` | `0.5 + 2^-4` | same | `complex_polygamma.md` |
| `polygamma` | complex, $x=1/2$, $n\ge3$, $\vert y\vert\ge n/8+9$; real component for odd $n$, imaginary for even $n$ | `0.5 + 2^-28` | `0.5 + 2^-5` | same | `complex_polygamma_fourier.md` |
| `polygamma` | complex, $n\ge321$, $x\ge1/2$, $0<\vert y\vert\le 2^{-59}x/(n+1)$ (rounded cutoff) | `0.5 + 2^-28` | `0.5 + 2^-3` | same | `complex_polygamma_higher_cold.md` |
| `polygamma` | complex, $n\ge321$, $x$ a nonpositive integer or negative half-integer, $0<\vert y\vert\le 2^{-60}/(n+1)$ (rounded cutoff) | signed overflow on the pole coordinate; `0.5 + 2^-28` on the other | signed overflow on the pole coordinate; `0.5 + 2^-3` on the other | same | `complex_polygamma_higher_cold.md` |
| `polygamma` | complex, $n\ge321$, $x<1/2$, $0<\vert g\vert<1/2$, $0<\vert y\vert<1$, $(n+1)2^{24}\vert y\vert\le\vert g\vert$ | signed overflow | signed overflow | — | `complex_polygamma_higher_cold.md` |
| `polygamma` | complex, supported direct or reflected wedge; coordinate passes the overflow-sign test | signed overflow | signed overflow | — | `complex_polygamma_overflow.md`, `complex_polygamma_fourier.md` |
| `beta` | complex, off axes | `0.5 + 2^-7 ULP(S)` | `0.5 + 2^-2 ULP(S)` | `0.75 + 2^-2 ULP(S)` | `complex_beta.md`, `complex_beta_series.md`, `complex_narrow.md` |

### Real notes

- `gamma` is $\Gamma(x)$: $\pm\infty$ at $\pm 0$, NaN at the negative
  integers and at $-\infty$, $+\infty$ at $+\infty$ and from the overflow
  threshold on; for $x < 0$ it carries the sign of $\sin\pi x$, $\pm 0$ where
  the value is below half the least subnormal.
- `lgamma` is $\ln|\Gamma(x)|$: $+\infty$ at $\pm 0$, the negative integers,
  and $\pm\infty$; $+0$ at 1 and 2. Its relative bound holds next to its
  32 negative zeros in $(-18, -2)$, where results fall to $2^{-56}$.
- `digamma` ($\psi$), `trigamma` ($\psi'$), `tetragamma` ($\psi''$), and
  `polygamma` ($\psi^{(n)}$): `polygamma(x, order)` rounds `order` to the
  nearest integer (halfway cases away from zero) for $0 \le n \le 2^{63} - 1$
  (NaN otherwise, with lossless `i64` forwarding on `Real`, `Complex`, and
  `Number`). At $\pm 0$, odd orders give $+\infty$ and even orders give
  $\mp\infty$; at negative integers, odd orders give $+\infty$ and even orders
  give NaN; at $-\infty$, all orders give NaN; at $+\infty$, $\psi = +\infty$,
  odd $n \ge 1$ give $+0$, and even $n \ge 2$ give $-0$. Below $-1/4$, odd
  orders are strictly positive while even orders ($n = 0, 2, 4, \dots$) cross
  one simple zero per negative unit interval; root neighborhoods evaluate in
  256-bit fixed precision with globally certified binary64 root separation
  (`polygamma_reflection.md`, `polygamma_higher_reflection.md`), preserving
  exact signs and final-result ULP bounds across the entire real line.
- `beta` is $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$: symmetric in $(a, b)$,
  NaN at nonpositive integer poles unless $a < 0$ and $b > 0$ are integers with
  $a + b \le 0$ where the removable-singularity limit
  $B(-m, n) = (-1)^n B(n, m - n + 1)$ is finite (`beta_reflection.md`), and
  $\pm\infty$ at $\pm 0$ paired with a non-pole operand.

### Complex notes

- **Symmetries and axes:** Every complex Eulerian function commutes with
  conjugation bit for bit ($f(\bar z) = \overline{f(z)}$,
  $B(\bar a, \bar b) = \overline{B(a, b)}$) and matches the real kernel on the
  real axis (with imaginary part $\pm\pi\lfloor x\rfloor$ for `lgamma` at
  $x < 0$, and NaN at real nonpositive integer poles of `gamma`, `beta`, and
  even-order `polygamma`). `polygamma(z, order)` rounds `order.re` to the
  nearest integer (halfway cases away from zero, ignoring `order.im`)
  for $0 \le n \le 2^{63} - 1$, returning $(\mathrm{NaN}, \mathrm{NaN})$
  otherwise. For $n \ge 16384$, the overflow wedge occurs if an argument $w$
  of its right-half-plane kernel satisfies
  $\tfrac{1}{2}\sqrt{n + 1} < |w| < 9 + \tfrac{11}{32}(n + 1)$, where
  $S_{n}(w) > 2^{1130} \gg \Omega$. For $\operatorname{Re}z \ge 1/2$, $w = z$
  up to conjugation. The right-half-plane kernel covers the near-real strip
  and tests for signed overflow using normalized direct sums (including
  two-word integer powers and a per-coordinate error bound for small
  components), Euler–Maclaurin with up to 160 corrections, a sixteenth-order
  steep-angle difference expansion, and two-word quadrature near a harmonic.
  The one-sided integer-power retry extends to $y/\sqrt{n+1} \le 32768$ when
  $n+1 \le 2^{40}$ and the Fourier correction is negligible.
  For $y > \sqrt{n + 1}/2$ the reflected wedge can test the
  normalized Fourier and Hurwitz contributions together. Below $n/8 + 9$ it
  also uses a two-sided pole sum or Fourier dominance, with separate harmonic
  windows on quarter lines when $1 - x \ge 3y/4$ (and re-anchoring on adjacent
  harmonics when the peak harmonic vanishes in one coordinate). On integer and
  half-integer lines the pole-free coordinate comes from the regular
  right-half-plane kernel. At lower heights with $x < 1/2$, a normalized
  nearest-pole sum certifies the signs (using the exact leading-pole sign on
   half-integer lines for $0 < (n + 1)y \le 1/4$). On $x = 1/2$, the
   reflection coordinate uses the final-result Fourier bound from the table
   at $y \ge n/8 + 9$. At $\sqrt{n + 1}/2 \le y < n/8 + 9$, a Fourier
   window can certify its signed overflow (`complex_polygamma_overflow.md`,
   `complex_polygamma_fourier.md`). Wedge coordinates for which no applicable
   evaluation or sign test succeeds return NaN.
- **Mixed magnitudes off the real axis:**
  - `gamma`: $S = |\Gamma(z)|$, evaluated via $1216$-bit fixed point beyond
    $(-64, 64)^2$ (`complex_gamma.md`).
  - `lgamma`: principal log-gamma (continuous off $(-\infty, 0]$), with
    $S = |\ln\Gamma(z)| + |z|(1 + |\ln|z||) + 1$.
  - `digamma`, `trigamma`, `tetragamma`, `polygamma`: for $n \in \lbrace 0, 1, 2\rbrace$,
    $S_{n}$ is the sum of magnitudes of the upward recurrence poles and shifted
    evaluation (plus $|T_{n}(z)|$ for $\operatorname{Re} z < 1/2$,
    `complex_polygamma.md`). For $n \ge 3$ in the right half-plane
    ($\operatorname{Re} z \ge 1/2$), $S_{n}$ sums the magnitudes of the upward
    recurrence poles and the shifted value at the radius $9 + 11(n + 1)/32$.
    In the left half-plane, it also accounts for the terms of the reflection
    formula as specified in `complex_polygamma_higher.md`.
  - `beta`: $S = |B(a, b)|$, symmetric in $(a, b)$, returning $(+0, +0)$ when
    neither $a$ nor $b$ is a real pole while $a + b$ is an exact nonpositive
    integer, and evaluated outside the $(-64, 64)^4$ fast domain via
    `ComplexGamma::cold_beta` and `FixedPower`
    (`complex_beta.md`, `complex_beta_series.md`).

---

## Zeta functions

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `zeta` | real | `0.5 + 2^-10` | `0.5 + 2^-3.19` | none | `zeta.md` |
| `zeta` | complex, real axis | `0.5 + 2^-10` | `0.5 + 2^-3.19` | none | `zeta.md`, `complex_zeta.md` |
| `zeta` | complex, off axis (outside uncomputable strip) | `0.5 + 2^-9 ULP(S)` | `0.5 + 2^-3 ULP(S)` | same | `complex_zeta.md`, `complex_zeta_rs.md` |
| `zeta_deriv` | real, supported domain ($0 \le n \le 2^{63} - 1$) | `0.5 + 2^-9` | `0.5 + 2^-3` | same | `zeta_deriv.md`, `zeta_deriv_f32.md`, `zeta_deriv_neg.md`, `zeta_deriv_cold.md`, `zeta_deriv_neg_cold.md`, `zeta_deriv_quad.md` |
| `zeta_deriv` | complex, real axis | `0.5 + 2^-9` | `0.5 + 2^-3` | same | `zeta_deriv.md`, `complex_zeta_deriv.md` |
| `zeta_deriv` | complex, off axis (supported domain) | `0.5 + 2^-6 + 2^-6 ULP(S)` | `0.5 + 2^-2 + 2^-3 ULP(S)` | same | `complex_zeta_deriv.md`, `complex_zeta_deriv_f32.md`, `complex_zeta_deriv_fast.md`, `complex_zeta_deriv_lhp.md`, `complex_zeta_deriv_cold.md`, `complex_zeta_deriv_cauchy.md`, `complex_zeta_deriv_jet.md`, `complex_zeta_deriv_rs.md` |

- **Real `zeta`:** $\zeta(x)$ is NaN at $1$ and $-\infty$, $+1$ at $+\infty$
  and for $x \ge 54$ (`f64`) / $x \ge 25$ (`f32`), $-1/2$ at $\pm 0$, and $+0$
  at all negative even integers (including $x \le -2^{53}$ in `f64` and
  $x \le -2^{24}$ in `f32`). Non-even operands below $-270$ (`f64`) or $-70$
  (`f32`) overflow to $\pm\infty$ with the exact sign of $\sin(\pi x/2)$. No
  nonzero real result is subnormal (`zeta.md`).
- **Complex `zeta`:** Commutes with conjugation bit for bit
  ($\zeta(\bar z) = \overline{\zeta(z)}$) and matches the real kernel on the
  real axis (preserving the sign of $\pm 0$ in the imaginary part, returning
  $(\mathrm{NaN}, \mathrm{NaN})$ when the real value is NaN). $+\infty + iy$
  (non-NaN $y$) returns $(1, \pm 0)$; $-\infty + iy$, finite $x \pm i\infty$,
  and the uncomputable critical strip $-6 < \operatorname{Re} z < 7$ with
  $|\operatorname{Im} z| > 2^{28}$ return $(\mathrm{NaN}, \mathrm{NaN})$.
  Off the real axis, $S = 1$ for $\operatorname{Re}\zeta$ and $S = 2^{-x}$ for
  $\operatorname{Im}\zeta$ when $x \ge 55$;
  $S = |\zeta(z)| + \sum_{k=1}^{N} k^{-x}$ for $-1/2 \le x < 55$ (plus
  $|\chi(z)|\sum_{k=1}^{N} k^{x-1}$ on the Riemann–Siegel regime $y > 256$);
  and $S(z) = |\chi(z)| S(1 - \bar z)$ for $x < -1/2$ (`complex_zeta.md`,
  `complex_zeta_rs.md`).
- **Real `zeta_deriv`:** $\zeta^{(n)}(x)$ rounds `order` to the nearest integer
  (halfway cases away from zero) for $0 \le n \le 2^{63} - 1$ (`NaN` otherwise,
  with lossless `i64` forwarding on `Real`, `Complex`, and `Number`),
  delegating $n = 0$ identically to `zeta`. For $n \ge 1$, $x = 1$ gives
  $-\infty$ (odd $n$) or `NaN` (even $n$), $+\infty$ gives $(-1)^{n}0$, and
  $-\infty$ gives `NaN`. All $x \ge 0$ ($0 \le n \le 2^{63} - 1$) and
  $-270 < x < 0$ ($1 \le n \le 600$) meet the stated relative bound, including
  subnormals, whenever the `Wide` guard or the certified `Quad` domain and
  separation gate clears; uncertified real zeros on $x < -1$, unseparated
  far-negative inputs ($x \le -270$, including $n = 1$ within $2^{-205}$ of a
  zero), and $n > 600$ outside the pole disk $|x - 1| \le R_{\text{pole}}(n)$
  and positive peak/Dirichlet domains return `NaN` (`zeta_deriv.md`,
  `zeta_deriv_cold.md`, `zeta_deriv_neg_cold.md`, `zeta_deriv_quad.md`).
- **Complex `zeta_deriv`:** Rounds $\operatorname{Re}(\text{order})$ to the
  nearest integer (ties away from zero, ignoring $\operatorname{Im}(\text{order})$)
  for $0 \le n \le 2^{63} - 1$ (`(NaN, NaN)` otherwise), delegates $n = 0$ to
  complex `zeta`, commutes with conjugation bit for bit
  ($\zeta^{(n)}(\bar z) = \overline{\zeta^{(n)}(z)}$), and matches real
  `zeta_deriv` on the real axis (preserving signed imaginary zero and returning
  `(NaN, NaN)` when the real value is `NaN`). For $n \ge 1$, $+\infty + iy$
  with finite $y$ gives $((-1)^{n}0, 0\cdot\operatorname{sgn}(y))$ and all
  other nonfinite inputs give `(NaN, NaN)`. Off the real axis, the mixed
  magnitude is $S = \max(|\operatorname{Re}\zeta^{(n)}(z)|, |\operatorname{Im}\zeta^{(n)}(z)|)$.
  Complex Dirichlet tails round each component after applying its phase, so one
  component can remain finite even when the other overflows; for $n \ge 50000$
  above the peak band, the shifted Dirichlet window determines overflow signs
  for $n/x \le 8.8$.
- **Complex `zeta_deriv` acceptance gates:** Where accuracy cannot be certified
  to the stated bound, the kernel returns `NaN` (componentwise for uncertified
  overflow/pole minor components, `(NaN, NaN)` otherwise): inside the
  high-$|y|$ strip ($|y| > 2^{28}$, $|x| < 23.5 + 0.7n$), for $n > 600$ outside
  the pole/peak/Dirichlet domains, when a finite unshifted Dirichlet sum
  cancels past $2^{24}$ or hits its cutoff without dropping, when a
  left-half-plane jet fails on $x \le -270$ or $|y| > 2^{28}$, or when all
  applicable stages (Euler–Maclaurin jets, Riemann–Siegel, tiny-$y$
  linearization, and the four-gate Saddle-Radius Cauchy integrator) reject due
  to cancellation or remainder bounds (`complex_zeta_deriv.md`,
  `complex_zeta_deriv_cold.md`, `complex_zeta_deriv_cauchy.md`,
  `complex_zeta_deriv_jet.md`, `complex_zeta_deriv_rs.md`). Because binary32
  has a wider target allowance, binary32 can return a certified finite value at
  high-cancellation strip points where binary64 returns `(NaN, NaN)`; each
  format's bound holds wherever that format returns a finite value.

---

## Elliptic integrals

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `elliptic_k` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `elliptic.md` |
| `elliptic_e` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `elliptic.md` |

- Complete elliptic integrals $K(m)$ and $E(m)$ of parameter $m = k^2 \le 1$:
  NaN for $m > 1$ and $+\infty$, $K(1) = +\infty$, $E(1) = 1$,
  $K(\pm 0) = E(\pm 0) = \operatorname{RN}(\pi/2)$, $K(-\infty) = +0$, and
  $E(-\infty) = +\infty$. No finite in-domain operand overflows or produces a
  subnormal result in either format.

---

## Lambert W

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `lambert_w` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `lambert.md` |

- Real branches $W_{0}$ ($x \in [-1/e, \infty)$) and $W_{-1}$ ($x \in [-1/e, 0)$)
  solving $we^{w} = x$. The branch parameter rounds to nearest integer with ties
  away from zero; branches outside $\lbrace -1, 0\rbrace$, NaN, and operands
  strictly below $-1/e$ (including $-\operatorname{RN}(1/e)$ in both formats)
  return NaN. On $W_{0}$, $+\infty \mapsto +\infty$ and $\pm 0 \mapsto \pm 0$;
  on $W_{-1}$, $\pm 0 \mapsto -\infty$ and $x > 0$ returns NaN.

---

## Orthogonal polynomials

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `hermite` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `hermite.md`, `hermite_continuous.md`, `hermite_saddle.md`, `hermite_cold.md` |
| `assoc_legendre` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | `legendre.md`, `legendre_math.md`, `legendre_continuous.md`, `legendre_cold.md`, `legendre_quad.md` |

- Real Hermite function $H_{\nu}(x)$ for continuous degree $\nu$ and real
  argument $x$, reducing to the physicists' Hermite polynomials at nonnegative
  integers. NaN or nonfinite $\nu$ returns NaN; $H_{0}(x) = 1$ for every
  non-NaN $x$; $H_{1}(x) = 2x$; at $x = \pm 0$, odd positive integer degrees
  $2k + 1$ preserve signed zero as $\operatorname{copysign}(0, (-1)^{k} x)$.
  Inside the high-degree oscillatory overflow strips ($\nu > 512$ with
  $|x| < \sqrt{2\nu + 3}$, or non-integer $\nu > 280$ with
  $-2\sqrt{\nu} < x < 0$), where the envelope exceeds binary64 overflow,
  unresolved overflow signs return NaN.
- Real associated Legendre (Ferrers) function $P_{\nu}^{\mu}(x)$ on $[-1, 1]$
  with the Condon–Shortley phase (NIST DLMF 14.3.1), satisfying degree symmetry
  $P_{-\nu - 1}^{\mu}(x) = P_{\nu}^{\mu}(x)$ (DLMF 14.9.5). Any NaN operand,
  nonfinite $\nu$ or $\mu$, or $|x| > 1$ returns NaN; integer degrees and
  orders with $m > n$ vanish identically; endpoints $x = \pm 1$ and $x = 0$
  follow DLMF 14.8.1–14.8.2, 14.9.8/14.9.10, and 14.5.1 for all finite
  $\nu, \mu$. Outside the proved interior gate ($|\nu'|, |\mu| \le 512$, or
  $\nu' \in (512, 2^{36}]$ with $|\mu| \le 64$ on the Hobson or near-endpoint
  hypergeometric regimes, plus $\nu' \in \lbrace 0, 1\rbrace$ and strict
  underflow on $x > 0, \mu \le -180$), the kernel returns NaN.

---

## Rounding

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `floor`, `ceil`, `round`, `trunc`, `fract` | real | `0` | `0` | same | `rounding.md` |
| `floor`, `ceil`, `round`, `trunc`, `fract` | complex | `0` | `0` | same | `rounding.md` |

- `floor`, `ceil`, `round`, and `trunc` preserve zeros, infinities, and NaN;
  `fract` is $x - \operatorname{trunc}(x)$ (NaN at $\pm\infty$).
- Complex rounding applies the real function to each component.
