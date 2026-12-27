# Proved error bounds

Every native kernel has a proved error bound over its whole domain, in ULP of
the exact result (upper binade at powers of two; subnormal grid for subnormal
results). Each bound is proved in the `.md` file beside its kernel under
`src/functions/logic/` and checked against MPFR, MPC, and Arb via
`cargo run --release -p num_anafis_ulp`. Exact and IEEE scalar operations
(`heaviside`, `max`, `min`, `clamp`, `modulo`, `rem`) are implemented directly;
special functions not listed below have no proved kernel and return NaN.

## Quick index

| Section | Functions |
|---|---|
| [Arithmetic, norms, and roots](#arithmetic-norms-and-roots) | `abs`, `signum`, `recip`, `mul_add`, `*`, `/`, `sqrt`, `rsqrt`, `hypot`, `cbrt` |
| [Circular and inverse circular](#circular-and-inverse-circular) | `sin`, `cos`, `sin_cos`, `tan`, `cot`, `sec`, `csc`, `sin_pi`, `cos_pi`, `sinc`, `asin`, `acos`, `atan`, `atan2`, `acot`, `asec`, `acsc` |
| [Exponential and hyperbolic](#exponential-and-hyperbolic) | `exp`, `exp2`, `exp10`, `exp_m1`, `sinh`, `cosh`, `sinh_cosh`, `tanh`, `coth`, `sech`, `csch`, `asinh`, `acosh`, `atanh`, `acoth`, `asech`, `acsch` |
| [Logarithms and powers](#logarithms-and-powers) | `ln`, `log2`, `log10`, `ln_1p`, `log`, `pow` |
| [Error functions](#error-functions) | `erf`, `erfc`, `erfcx`, `erfi`, `dawson`, `faddeeva` |
| [Eulerian functions](#eulerian-functions) | `gamma`, `lgamma`, `digamma`, `trigamma`, `tetragamma`, `polygamma`, `beta` |
| [Zeta functions](#zeta-functions) | `zeta`, `zeta_deriv` |
| [Elliptic integrals](#elliptic-integrals) | `elliptic_k`, `elliptic_e` |
| [Lambert W](#lambert-w) | `lambert_w` |
| [Orthogonal polynomials](#orthogonal-polynomials) | `hermite`, `assoc_legendre` |
| [Bessel functions](#bessel-functions) | `bessel_j`, `bessel_y`, `bessel_i`, `bessel_k` |
| [Rounding](#rounding) | `floor`, `ceil`, `round`, `trunc`, `fract` |

## Conventions

- **Formats:** `Narrow` is `f32` / `Complex<f32>` (including binary32
  subnormals); `Wide` is `f64` / `Complex<f64>`. In `Wide subnormal`, `same`
  means the `Wide` bound also holds in the binary64 subnormal range, `none`
  means no nonzero finite result is subnormal in binary64, and `—` means the
  subnormal regime is not applicable (results stay normal or overflow).
- **Complex and mixed bounds:** Complex bounds are per component. Where a
  component cancels on a curve of operands, `0.5 + 2^-k ULP(S)` means half an
  ULP of the result plus $2^{-k}$ ULP of the stated cancelling-term magnitude
  $S$.
- **Hardware FMA:** Applies on IEEE-754 hardware FMA targets (x86/x86-64 with
  compile-time `+fma` or runtime detection under `std`, `AArch64`, RISC-V `+d`,
  LoongArch `+d`, ARM `+vfp4 +fp64`, PowerPC64, and s390x hard-float;
  compile-time targets work in both `std` and non-test `no_std`).
- **Notation:** In parity tables, `—` marks functions neither even nor odd. In
  reflected polygamma rows, $g = x - \operatorname{round}(x) \in [-1/2, 1/2]$
  is the signed distance to the nearest integer.

---

## Arithmetic, norms, and roots

| Operation | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `abs`, `signum` | real | `0` | `0` | same | exact |
| `recip` | real | `0.5` | `0.5` | same | IEEE 754 division |
| `mul_add` | real | `0.5` | `0.5` | same | [fused.md][fused] |
| `sqrt` | real | `0.5` | `0.5` | same | [root.md][root] |
| `rsqrt` | real | `< 0.854` | `< 0.854` | same | [root.md][root] |
| `hypot` | real | `0.5 + 2^-28` | `0.5 + 2^-49` | `0.5` | [norm.md][norm] |
| `cbrt` | real | `0.5 + 2^-26` | `0.5 + 2^-46` | same | [cbrt.md][cbrt] |
| `*` | complex | `0.5 + 2^-29` | `1.5` (FMA) / `< 2` (no FMA) | `1.25` | [product.md][product] |
| `/`, `recip` | complex | `0.5 + 2^-27` | `0.5 + 2^-47` | `0.75 + 2^-48` | [quotient.md][quotient] |
| `mul_add` | complex | `0.5 + 2^-28` | `0.5 + 2^-33` | `0.5` | [complex_fused.md][complex_fused] |
| `abs` | complex | `0.5 + 2^-28` | `0.5 + 2^-49` | `0.5` | [norm.md][norm] |
| `signum`, `sqrt` | complex | `0.5 + 2^-27` | `0.5 + 2^-47` | `0.75 + 2^-48` | [norm.md][norm] |
| `rsqrt` | complex | `0.5 + 2^-26` | `0.5 + 2^-46` | `0.75 + 2^-47` | [norm.md][norm] |
| `hypot` | complex | `0.5 + 2^-25` | `0.5 + 2^-37` | `0.75 + 2^-47` | [complex_hypot.md][complex_hypot] |
| `cbrt` | complex | `0.5 + 2^-22` | `0.5 + 2^-38` | `0.75 + 2^-46` | [cbrt.md][cbrt] |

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
| `sin`, `cos`, `sin_cos`, `sec`, `csc` | real | `0.5 + 2^-21` | `0.5 + 2^-7` | same | [sine.md][sine] |
| `tan`, `cot` | real | `0.5 + 2^-20` | `0.5 + 2^-6` | same | [sine.md][sine] |
| `sinc` | real | `0.5 + 2^-21` | `0.5 + 2^-7` | `0.75 + 2^-8` | [sine.md][sine] |
| `sin_pi`, `cos_pi` | real | `0.5 + 2^-21` | `0.5 + 2^-7` | `0.75 + 2^-52` | [half_turns.md][half_turns], [sine.md][sine] |
| `atan`, `acot` | real | `0.5 + 2^-20` | `0.5 + 2^-9` | same | [arctangent.md][arctangent] |
| `atan2` | real | `0.5 + 2^-20` | `0.5 + 2^-8` | same | [arctangent.md][arctangent] |
| `asin`, `acos`, `acsc`, `asec` | real | `0.5 + 2^-29` | `0.5 + 2^-10` | same | [arcsine.md][arcsine] |
| `sin`, `cos`, `sin_cos` | complex | `0.5 + 2^-20` | `0.5 + 2^-5` | `0.75 + 2^-6` | [complex_hyperbolic.md][complex_hyperbolic] |
| `sin_pi`, `cos_pi` | complex | `0.5 + 2^-19` | `0.5 + 2^-4` | `0.75 + 2^-6` | [complex_hyperbolic.md][complex_hyperbolic] |
| `tan`, `cot`, `sec`, `csc` | complex | `0.5 + 2^-19` | `0.5 + 2^-5` | `0.75 + 2^-6` | [tangent.md][tangent] |
| `sinc` | complex, disk | `0.5 + 2^-21` | `0.5 + 2^-7` | `0.75 + 2^-8` | [complex_sinc.md][complex_sinc] |
| `sinc` | complex, outside | `0.5 + 2^-19 ULP(S)` | `0.5 + 2^-6 ULP(S)` | same | [complex_sinc.md][complex_sinc] |
| `atan`, `acot` | complex, Re | `0.5 + 2^-20` | `0.5 + 2^-8` | same | [complex_area_tangent.md][complex_area_tangent] |
| `atan`, `acot` | complex, Im | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [complex_area_tangent.md][complex_area_tangent] |
| `atan2` | complex, Re | `0.5 + 2^-20` | `0.5 + 2^-8` | same | [complex_bearing.md][complex_bearing] |
| `atan2` | complex, Im | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [complex_bearing.md][complex_bearing] |
| `asin`, `acos`, `acsc`, `asec` | complex, Re | `0.5 + 2^-20` | `0.5 + 2^-8` | same | [complex_area_sine.md][complex_area_sine] |
| `asin`, `acos`, `acsc`, `asec` | complex, Im | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [complex_area_sine.md][complex_area_sine] |

### Real notes

- Every finite argument is reduced accurately enough for the bound, including
  binary64 values closest to multiples of $\pi/2$ ([reduction.md][reduction]).
  NaN and infinities give NaN, except $\operatorname{sinc}(\pm\infty) = +0$.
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
  NaN components. Inside $\operatorname{RN}(a^2) + \operatorname{RN}(b^2) \le 1$
  the bound is relative; outside it each component vanishes on curves
  ($a \approx k\pi$ or $\tan a \approx a$) with $S$ the sum of magnitudes of
  the two terms of $\bar z\sin z/|z|^2$. Components overflow when the computed
  value (within $2^{-57}S$) reaches the threshold; for $|b| \ge 2800$ they are
  infinite when the bracket exceeds $2^{-51}$ of its terms and NaN otherwise.
- **Complex `atan`, `acot`, and `atan2`:** `atan` and `acot` are
  $-i\operatorname{atanh}(iz)$ and $i\operatorname{acoth}(iz)$, matching the
  real functions on the axes bit for bit. `atan2(y, x)` is
  $-i\operatorname{Log}((x + iy)/\sqrt{x^2 + y^2})$ ($\arctan y$ at $x = 1$):
  real `atan2` bit for bit on the real axis with imaginary zero equal to the
  IEEE difference of $ad$ and $bc$ ($x = a + ib$, $y = c + id$);
  $\mathrm{NaN} \pm i\infty$ at $x \pm iy = 0$; NaN for other infinite or NaN
  components; principal values on the cuts.
- **Complex `asin`, `acos`, `acsc`, `asec`:** Cuts $|x| \ge 1$ on the real axis
  (taking the side of the sign of $y$); follow C11 Annex G (G.6.1.1,
  $\arcsin z = -i\operatorname{asinh}(iz)$), with NaN imaginary part signing an
  open infinite part as $+0$ would. `acsc` and `asec` evaluate at $1/z$
  ($1/z = \pm 0 \mp i0$ at infinities, $\pm\infty \mp i\infty$ at
  $\pm 0 \pm i0$). All four match the real kernels bit for bit on the axes.

---

## Exponential and hyperbolic

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `exp`, `exp2`, `exp10` | real | `0.5 + 2^-18` | `0.5 + 2^-6` | `0.75 + 2^-7` | [exp.md][exp] |
| `exp_m1` | real | `0.5 + 2^-20` | `0.5 + 2^-6` | same | [exp.md][exp] |
| `sinh`, `sinh_cosh` | real | `0.5 + 2^-21` | `0.5 + 2^-12` | same | [sinh.md][sinh] |
| `csch` | real | `0.5 + 2^-21` | `0.5 + 2^-12` | `0.75 + 2^-13` | [sinh.md][sinh] |
| `cosh` | real | `0.5 + 2^-21` | `0.5 + 2^-14` | same | [sinh.md][sinh] |
| `sech` | real | `0.5 + 2^-21` | `0.5 + 2^-14` | `0.75 + 2^-15` | [sinh.md][sinh] |
| `tanh` | real | `0.5 + 2^-20` | `0.5 + 2^-12` | same | [sinh.md][sinh] |
| `coth` | real | `0.5 + 2^-20` | `0.5 + 2^-11` | same | [sinh.md][sinh] |
| `asinh`, `acsch` | real | `0.5 + 2^-19` | `0.5 + 2^-8` | same | [area_sine.md][area_sine] |
| `acosh` | real | `0.5 + 2^-17` | `0.5 + 2^-8` | same | [area_sine.md][area_sine] |
| `asech` | real | `0.5 + 2^-16` | `0.5 + 2^-8` | same | [area_sine.md][area_sine] |
| `atanh`, `acoth` | real | `0.5 + 2^-29` | `0.5 + 2^-8` | same | [area_tangent.md][area_tangent] |
| `exp`, `exp2` | complex | `0.5 + 2^-17` | `0.5 + 2^-5` | `0.75 + 2^-6` | [exponential/complex.md][exp_complex] |
| `exp10` | complex | `0.5 + 2^-17` | `0.5 + 2^-4` | `0.75 + 2^-5` | [exponential/complex.md][exp_complex] |
| `exp_m1` | complex, Re | `0.5 + 2^-19 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | [minus_one.md][minus_one] |
| `exp_m1` | complex, Im | `0.5 + 2^-20` | `0.5 + 2^-5` | `0.75 + 2^-6` | [minus_one.md][minus_one] |
| `sinh`, `cosh`, `sinh_cosh` | complex | `0.5 + 2^-20` | `0.5 + 2^-5` | `0.75 + 2^-6` | [complex_hyperbolic.md][complex_hyperbolic] |
| `tanh`, `coth`, `sech`, `csch` | complex | `0.5 + 2^-19` | `0.5 + 2^-5` | `0.75 + 2^-6` | [tangent.md][tangent] |
| `asinh`, `acosh`, `acsch`, `asech` | complex, Re | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [complex_area_sine.md][complex_area_sine] |
| `asinh`, `acosh`, `acsch`, `asech` | complex, Im | `0.5 + 2^-20` | `0.5 + 2^-8` | same | [complex_area_sine.md][complex_area_sine] |
| `atanh`, `acoth` | complex, Re | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [complex_area_tangent.md][complex_area_tangent] |
| `atanh`, `acoth` | complex, Im | `0.5 + 2^-20` | `0.5 + 2^-8` | same | [complex_area_tangent.md][complex_area_tangent] |

### Real notes

- **Exponentials:** Overflow to $+\infty$ at the exact threshold; $+0$
  (`exp_m1`: $-1$) at $-\infty$; `exp_m1` keeps signed zeros.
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
  when its computed value — within relative $2^{-52.9}$ (`f64`) or $2^{-41.9}$
  (`f32`) of the exact one — reaches the threshold.
- **Complex `exp_m1`:** $e^z - 1$ with the special values of `exp` less 1 in
  the real part and real `exp_m1` on the real axis. Its real part
  $(e^a - 1)\cos b - 2\sin^2(b/2)$ cancels on $e^a\cos b = 1$ ($a > 0$,
  $\cos b > 0$), with $S = |(e^a - 1)\cos b| + 2\sin^2(b/2)$.
- **Hyperbolic:** `sinh`, `cosh`, and `tanh` follow C11 Annex G (G.6.2.5,
  G.6.2.4, G.6.2.6) with parity and conjugation symmetry. Where Annex G leaves
  a sign open: `sinh` keeps the zero or infinite real part; `cosh` gives
  $+\infty$ and an imaginary zero signed as the product of component signs;
  `tanh` gives $\pm 1 \pm i0$ (sign of $y$) at infinite real part and infinite
  or NaN imaginary part. `coth`, `sech`, and `csch` are the reciprocals at
  infinite/NaN components, except `sech` and `csch` at infinite real part and
  infinite/NaN imaginary part take zeros signed as their numerators
  $-\sinh a\sin b$, $\sinh a$, and $-\sin b$. Only `coth` and `csch` near zero
  overflow (within relative $2^{-57}$ for `f64` or $2^{-43}$ for `f32` of the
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
| `ln` | real | `0.5 + 2^-19` | `0.5 + 2^-7` | same | [log.md][log] |
| `log2`, `log10` | real | `0.5 + 2^-19` | `0.5 + 2^-6` | same | [log.md][log] |
| `ln_1p` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [log.md][log] |
| `log` | real | `0.5 + 2^-18` | `0.5 + 2^-6` | same | [log.md][log] |
| `pow` | real | `0.5 + 2^-17` | `0.5 + 2^-5` | `0.75 + 2^-6` | [pow.md][pow] |
| `ln`, `ln_1p` | complex, Re | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [logarithm/complex.md][log_complex], [complex_binary32.md][complex_binary32] |
| `log2`, `log10` | complex, Re | `0.5 + 2^-18` | `0.5 + 2^-6` | same | [logarithm/complex.md][log_complex], [complex_binary32.md][complex_binary32] |
| `ln`, `log2`, `log10`, `ln_1p` | complex, Im | `0.5 + 2^-20` | `0.5 + 2^-8` | same | [logarithm/complex.md][log_complex], [complex_binary32.md][complex_binary32] |
| `log` | complex, zero part | `0.5 + 2^-16` | `0.5 + 2^-5` | same | [complex_base.md][complex_base], [complex_binary32.md][complex_binary32] |
| `log` | complex, general | `0.5 + 2^-15 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | [complex_base.md][complex_base], [complex_binary32.md][complex_binary32] |
| `pow` | complex, axis & real $w$ | `0.5 + 2^-28` | `0.5 + 2^-4` | `0.75 + 2^-5` | [complex_power.md][complex_power] |
| `pow` | complex, general | `0.5 + 2^-16 ULP(S)` | `0.5 + 2^-4 ULP(S)` | `0.75 + 2^-4 ULP(S)` | [complex_power.md][complex_power], [complex_power_wide.md][complex_power_wide], [complex_power_fixed.md][complex_power_fixed] |

### Real notes

- **Logarithms:** $-\infty$ at $\pm 0$, NaN below 0, $+\infty$ at $+\infty$;
  exact whenever representable ($\ln 1 = +0$, $\log_2 2^k = k$,
  $\log_{10} 10^n = n$). `ln_1p` keeps $\pm 0$, gives $-\infty$ at $-1$, and
  NaN below $-1$. `log(x, b)` is $\ln x/\ln b$ (IEEE quotient where either
  logarithm is infinite, NaN, or zero).
- **Real `pow`:** Follows IEEE 754-2019 `pow`: $x^{\pm 0} = 1$ and $1^y = 1$
  even for NaN; negative finite $x$ requires an integer $y$. Pre-rounding value
  is within relative $2^{-58}$ (`f32`: $2^{-41}$) of $x^y$; the ULP bound
  excludes that overflow band ([pow.md][pow]).

### Complex notes

- **Logarithms (`ln`, `log2`, `log10`, `ln_1p`):** `ln` follows C11 Annex G
  (G.6.3.2) and commutes with conjugation; imaginary part is
  $\operatorname{atan2}(y, x)$ (F.10.1.4), so the cut $x < 0$ takes the sign of
  $y$; real part is $+\infty$ if either component is infinite (even with NaN),
  NaN for another NaN, $-\infty$ at $\pm 0 \pm i0$, exact real logarithm on the
  axes, and $+0$ when $|z| = 1$ exactly. `log2` and `log10` divide `ln` by
  $\ln 2$ and $\ln 10$; `ln_1p` matches real `ln_1p` bit for bit on the real
  axis for $x > -1/2$ (keeping $\pm 0$).
- **Complex `log(z, b)`:** $\ln z/\ln b$ (complex `/` of the `ln` values at
  zero, infinite, or NaN components or $b = 1$). With $\ln z = \lambda + i\theta$
  and $\ln b = \mu + i\phi$,
  $S_{\mathrm{re}} = (|\lambda\mu| + |\theta\phi|)/|\ln b|^2$ and
  $S_{\mathrm{im}} = (|\theta\mu| + |\lambda\phi|)/|\ln b|^2$ (exact $1 + i0$
  at $z = b$). Where any part of $\ln z$ or $\ln b$ is zero (positive real
  base, $z > 0$, or $|z| = 1$ or $|b| = 1$), the bound is relative; overflow
  threshold accuracy is $2^{-57}S$.
- **Complex `pow(z, w)`:** $z^w = e^{w\ln z} = e^A(\cos B + i\sin B)$ with
  $w = c + id$, $A = c\lambda - d\theta$, $B = c\theta + d\lambda$, and
  $S = |z^w|$ (ULP($S$) without upper exponent cap); commutes with conjugation
  bit for bit ($\bar z^{\bar w} = \overline{z^w}$).
  - *Axes with real $w$:* $|z|^c(\cos\pi cq + i\sin\pi cq)$ in exact half turns
    with relative bound: $(-1)^{1/2} = +0 + i$, $i^2 = -1 + i0$.
  - *Diagonals:* exact quarter turns with $+0$ for exact zeros:
    $(1 + i)^2 = +0 + 2i$.
  - *Huge exponents:* when $|c\lambda| + |d\theta|$ or
    $|c\theta'| + |d\lambda|$ exceeds $2^{36}$, $\ln z/\pi$ is evaluated in
    fixed point to $2^{-1205}$ and $B$ is reduced modulo $2\pi$ exactly.
  - *Special values:* $w = 0$ and $z = 1$ give $1$ even for NaN; otherwise
    complex `exp` of $w\ln z$ with exact zero times infinity taken as zero
    ($0^2 = +0 + i0$, $0^{-1} = +\infty - i0$, $0^i = \mathrm{NaN}$,
    $2^\infty = +\infty + i0$). Binary64 bounds exclude the $2^{-57}S$
    (relative $2^{-57}$ on an axis with real $w$) overflow bands.

---

## Error functions

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `erf` | real | `0.5 + 2^-21` | `0.5 + 2^-7` | same | [erf.md][erf] |
| `erfc` | real | `0.5 + 2^-17` | `0.5 + 2^-5` | same | [erf.md][erf] |
| `erfcx` | real | `0.5 + 2^-17` | `0.5 + 2^-5.75` | same | [erf.md][erf] |
| `erfi` | real | `0.5 + 2^-16` | `0.5 + 2^-4` | same | [dawson.md][dawson] |
| `dawson` | real | `0.5 + 2^-14` | `0.5 + 2^-6` | same | [dawson.md][dawson] |
| `faddeeva` | real | `0` | `0` | same | exact ($1$ at $\pm 0$, NaN elsewhere) |
| `faddeeva` | complex, $y \ge 0$ | `0.5 + 2^-13` | `0.5 + 2^-4.76` | same | [complex_error.md][complex_error], [faddeeva.md][faddeeva], [faddeeva_series.md][faddeeva_series], [faddeeva_narrow.md][faddeeva_narrow] |
| `faddeeva` | complex, $y < 0$ | `0.5 + 2^-13 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | [complex_error.md][complex_error], [faddeeva_wide.md][faddeeva_wide], [faddeeva_narrow.md][faddeeva_narrow] |
| `erfcx` | complex, $x \ge 0$ | `0.5 + 2^-13` | `0.5 + 2^-4.76` | same | [complex_error.md][complex_error], [faddeeva.md][faddeeva], [faddeeva_series.md][faddeeva_series], [faddeeva_narrow.md][faddeeva_narrow] |
| `erfcx` | complex, $x < 0$ | `0.5 + 2^-13 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | [complex_error.md][complex_error], [faddeeva_wide.md][faddeeva_wide], [faddeeva_narrow.md][faddeeva_narrow] |
| `dawson` | complex, $\vert y\vert \le 1/2$ off $[1/4, 5/4]$ (and Re on it) | `0.5 + 2^-14` | `0.5 + 2^-5` | same | [complex_error.md][complex_error], [faddeeva.md][faddeeva], [faddeeva_series.md][faddeeva_series], [faddeeva_narrow.md][faddeeva_narrow] |
| `dawson` | complex, elsewhere | `0.5 + 2^-13 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | [complex_error.md][complex_error], [faddeeva_wide.md][faddeeva_wide], [faddeeva_narrow.md][faddeeva_narrow] |
| `erf`, `erfc`, `erfi` | complex, off axes | `0.5 + 2^-13 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | [complex_error.md][complex_error], [faddeeva_wide.md][faddeeva_wide], [faddeeva_narrow.md][faddeeva_narrow] |

### Real special values

| Function | Parity | At $\pm 0$ | At $+\infty$ | At $-\infty$ |
|---|---|---|---|---|
| `erf` | odd | $\pm 0$ | $+1$ | $-1$ |
| `erfc` | — | $1$ | $+0$ | $2$ |
| `erfcx` | — | $1$ | $+0$ | $+\infty$ |
| `erfi` | odd | $\pm 0$ | $+\infty$ | $-\infty$ |
| `dawson` | odd | $\pm 0$ | $+0$ | $-0$ |
| `faddeeva` | — | $1$ | NaN | NaN |

- Saturation, underflow, and overflow thresholds round on the same side as the
  exact values. Real `faddeeva` is NaN for all $x \ne 0$, since
  $w(x) = e^{-x^2} + \tfrac{2i}{\sqrt\pi}D(x)$ is real only at zero.

### Complex symmetries, special values, and mixed bounds

- **Symmetries (bit for bit):** $w(-\bar z) = \overline{w(z)}$,
  $\operatorname{erfcx} z = w(iz)$, $\operatorname{erfi} z = -i\operatorname{erf}(iz)$,
  `dawson` and `erf` are odd, and `dawson`, `erf`, and `erfc` commute with
  conjugation. `Complex<f32>` widens the operand, evaluates single-word series
  ([faddeeva_narrow.md][faddeeva_narrow]), and narrows each component once.
- **Special values:** Any NaN component gives $(\mathrm{NaN}, \mathrm{NaN})$.
  On the axes where a component is an exact zero, complex kernels match the
  real kernels bit for bit:

  | Function | Real axis ($x \pm i0$) | Imaginary axis ($\pm 0 + iy$) | Infinite off-axis |
  |---|---|---|---|
  | `faddeeva` ($w$) | $e^{-x^2} + i\tfrac{2}{\sqrt\pi}D(x)$ | $\operatorname{erfcx} y \pm i0$ | $0$ ($y \ge 0$ or $\vert x\vert = \infty$, signs of $i/(\sqrt\pi z)$); NaN for $y = -\infty$ |
  | `erfcx` | $\operatorname{erfcx} x \mp i0$ | $w(-y + i0)$ | $w(iz)$ |
  | `dawson` ($D$) | $D(x) \pm i0$ | $\pm 0 + i\operatorname{Im} D(iy)$ ($\pm 0 + i(\pm\infty)$ at $\pm\infty$) | $0$ ($\vert x\vert = \infty$, signs of $1/(2z)$); NaN for $\vert y\vert = \infty$ |
  | `erf` | $\operatorname{erf} x \pm i0$ | $\pm 0 + i\operatorname{erfi} y$ | $\pm 1 \pm i0$ ($x = \pm\infty$, sign of $y$); NaN for $\vert y\vert = \infty$ |
  | `erfc` | $\operatorname{erfc} x \mp i0$ | $1 - i\operatorname{erfi} y$ | $0$ or $2$ with $\mp i0$ ($x = \pm\infty$, sign of $-y$); NaN for $\vert y\vert = \infty$ |
  | `erfi` | $\operatorname{erfi} x \pm i0$ | $\pm 0 + i\operatorname{erf} y$ | $-i\operatorname{erf}(iz)$ |

- **Exact proof bounds and mixed magnitudes:** [complex_error.md][complex_error]
  proves $0.5 + 2^{-4.76}$ ($w, \operatorname{erfcx}$), $0.5 + 2^{-5.35}$ ($D$),
  and $0.5 + 2^{-4.19}\text{ ULP}(S)$ in `Complex<f64>`, and
  $0.5 + 2^{-13.41}$, $0.5 + 2^{-14.76}$ ($D$), and
  $0.5 + 2^{-13.41}\text{ ULP}(S)$ in `Complex<f32>`. On each mixed component,
  $S$ is the sum of magnitudes of its cancelling terms plus the phase-reduction
  allowance $2^{-25}\min(1, 2|xy|)|e^{-z^2}||c|$.

---

## Eulerian functions

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `gamma` | real | `0.5 + 2^-15` | `0.5 + 2^-4.5` | `0.75 + 2^-5` | [gamma.md][gamma], [gamma_reflection.md][gamma_reflection] |
| `lgamma` | real | `0.5 + 2^-13` | `0.5 + 2^-7` | same | [gamma.md][gamma], [gamma_reflection.md][gamma_reflection] |
| `digamma` | real, $x \ge -1/4$ | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [polygamma.md][polygamma] |
| `digamma` | real, $x < -1/4$ | `0.5 + 2^-17` | `0.5 + 2^-3` | — | [polygamma_reflection.md][polygamma_reflection] |
| `trigamma` | real | `0.5 + 2^-19` | `0.5 + 2^-5.5` | same | [polygamma.md][polygamma], [polygamma_reflection.md][polygamma_reflection] |
| `tetragamma` | real, $x \ge -1/4$ | `0.5 + 2^-16` | `0.5 + 2^-4` | same | [polygamma.md][polygamma] |
| `tetragamma` | real, $x < -1/4$ | `0.5 + 2^-14` | `0.5 + 2^-2` | — | [polygamma_reflection.md][polygamma_reflection] |
| `polygamma` | real, $n \in \lbrace 0, 1, 2\rbrace$ | as above | as above | same | [polygamma.md][polygamma], [polygamma_reflection.md][polygamma_reflection] |
| `polygamma` | real, $n \ge 3$, $x \ge -1/4$ | `0.5 + 2^-13` | `0.5 + 2^-5` | same | [polygamma_higher.md][polygamma_higher], [polygamma_higher_cold.md][polygamma_higher_cold] |
| `polygamma` | real, odd $n \ge 3$, $x < -1/4$ | `0.5 + 2^-13` | `0.5 + 2^-5` | — | [polygamma_higher.md][polygamma_higher], [polygamma_higher_reflection.md][polygamma_higher_reflection] |
| `polygamma` | real, even $4 \le n \le 34$, $x < -1/4$, $0 < g < 1/2$ | `0.5 + 2^-13` | `0.5 + 2^-5` | — | [polygamma_higher.md][polygamma_higher], [polygamma_higher_reflection.md][polygamma_higher_reflection] |
| `polygamma` | real, even $4 \le n \le 34$, $x < -1/4$, $-1/2 < g < 0$ | `0.5 + 2^-10` | `0.5 + 2^-4` | — | [polygamma_higher.md][polygamma_higher], [polygamma_higher_reflection.md][polygamma_higher_reflection] |
| `polygamma` | real, even $n \ge 36$, $x < -1/4$ off half-integers | `0.5 + 2^-13` | `0.5 + 2^-8` | — | [polygamma_higher.md][polygamma_higher], [polygamma_higher_reflection.md][polygamma_higher_reflection] |
| `polygamma` | real, even $n \ge 4$, negative half-integers | `0.5 + 2^-13` | `0.5 + 2^-5` | same | [polygamma_higher.md][polygamma_higher], [polygamma_higher_cold.md][polygamma_higher_cold] |
| `beta` | real | `0.5 + 2^-11` | `0.5 + 2^-3` | `0.75 + 2^-4` | [beta.md][beta], [beta_reflection.md][beta_reflection] |
| `gamma` | complex, off axis | `0.5 + 2^-8 ULP(S)` | `0.5 + 2^-3 ULP(S)` | `0.75 + 2^-4 ULP(S)` | [complex_gamma.md][complex_gamma], [complex_gamma_series.md][complex_gamma_series], [complex_narrow.md][complex_narrow] |
| `lgamma` | complex, off axis | `0.5 + 2^-9 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | [complex_gamma.md][complex_gamma], [complex_gamma_series.md][complex_gamma_series], [complex_narrow.md][complex_narrow] |
| `digamma` | complex, off axis | `0.5 + 2^-16 ULP(S)` | `0.5 + 2^-6 ULP(S)` | same | [complex_polygamma.md][complex_polygamma], [complex_polygamma_series.md][complex_polygamma_series], [complex_narrow.md][complex_narrow] |
| `trigamma` | complex, off axis | `0.5 + 2^-16 ULP(S)` | `0.5 + 2^-4 ULP(S)` | same | [complex_polygamma.md][complex_polygamma], [complex_polygamma_series.md][complex_polygamma_series], [complex_narrow.md][complex_narrow] |
| `tetragamma` | complex, off axis | `0.5 + 2^-14 ULP(S)` | `0.5 + 2^-3 ULP(S)` | same | [complex_polygamma.md][complex_polygamma], [complex_polygamma_series.md][complex_polygamma_series], [complex_narrow.md][complex_narrow] |
| `polygamma` | complex, $n \in \lbrace 0, 1, 2\rbrace$ | as above | as above | same | [complex_polygamma.md][complex_polygamma], [complex_narrow.md][complex_narrow] |
| `digamma`–`polygamma` | complex, real axis | real bound | real bound | real subnormal | [polygamma.md][polygamma], [polygamma_higher.md][polygamma_higher] |
| `polygamma` | complex, $n \ge 3$, off axis (outside overflow wedge) | `0.5 + 2^-6 ULP(S)` | `0.5 + 2^-3 ULP(S)` | `0.75 + 2^-4 ULP(S)` | [complex_polygamma_higher.md][complex_polygamma_higher], [complex_polygamma_higher_wide.md][complex_polygamma_higher_wide], [complex_polygamma_higher_cold.md][complex_polygamma_higher_cold], [complex_polygamma_fourier.md][complex_polygamma_fourier] |
| `trigamma`, `tetragamma` | complex, $x = 1/2$ off axis (Re trigamma, Im tetragamma) | `0.5 + 2^-28` | `0.5 + 2^-4` | same | [complex_polygamma.md][complex_polygamma] |
| `polygamma` | complex, $x = 1/2$, $n \ge 3$, $\vert y\vert \ge n/8 + 9$ (Re odd, Im even) | `0.5 + 2^-28` | `0.5 + 2^-5` | same | [complex_polygamma_fourier.md][complex_polygamma_fourier] |
| `polygamma` | complex, $n \ge 321$, $x \ge 1/2$, $0 < \vert y\vert \le 2^{-59}x/(n + 1)$ | `0.5 + 2^-28` | `0.5 + 2^-3` | same | [complex_polygamma_higher_cold.md][complex_polygamma_higher_cold] |
| `polygamma` | complex, $n \ge 321$, $x \in -\mathbb{N} \cup (-\mathbb{N} - \tfrac12)$, $0 < \vert y\vert \le 2^{-60}/(n + 1)$ | overflow (pole) / `0.5 + 2^-28` | overflow (pole) / `0.5 + 2^-3` | same | [complex_polygamma_higher_cold.md][complex_polygamma_higher_cold] |
| `polygamma` | complex, $n \ge 321$, $x < 1/2$, $0 < \vert g\vert < 1/2$, $(n + 1)2^{24}\vert y\vert \le \vert g\vert$ | signed overflow | signed overflow | — | [complex_polygamma_higher_cold.md][complex_polygamma_higher_cold] |
| `polygamma` | complex, supported wedge passing overflow-sign test | signed overflow | signed overflow | — | [complex_polygamma_overflow.md][complex_polygamma_overflow], [complex_polygamma_steep.md][complex_polygamma_steep], [complex_polygamma_fourier.md][complex_polygamma_fourier] |
| `beta` | complex, off axes | `0.5 + 2^-7 ULP(S)` | `0.5 + 2^-2 ULP(S)` | `0.75 + 2^-2 ULP(S)` | [complex_beta.md][complex_beta], [complex_beta_series.md][complex_beta_series], [complex_narrow.md][complex_narrow] |

### Real notes

- **`gamma` and `lgamma`:** $\Gamma(x)$ gives $\pm\infty$ at $\pm 0$, NaN at
  negative integers and $-\infty$, $+\infty$ at $+\infty$ and past overflow,
  and carries the sign of $\sin\pi x$ for $x < 0$ ($\pm 0$ below half the least
  subnormal). $\ln|\Gamma(x)|$ gives $+\infty$ at $\pm 0$, negative integers,
  and $\pm\infty$, $+0$ at $1$ and $2$, and keeps its relative bound next to
  all 32 negative zeros in $(-18, -2)$.
- **`digamma`–`polygamma`:** `polygamma(x, order)` rounds `order` to nearest
  integer (ties away from zero) for $0 \le n \le 2^{63} - 1$ (NaN otherwise;
  lossless `i64` forwarding on `Real`, `Complex`, `Number`). At $\pm 0$, odd
  orders give $+\infty$ and even orders $\mp\infty$; at negative integers, odd
  orders give $+\infty$ and even orders NaN; at $-\infty$, all give NaN; at
  $+\infty$, $\psi = +\infty$, odd $n \ge 1$ give $+0$, even $n \ge 2$ give
  $-0$. Below $-1/4$, root neighborhoods of even orders evaluate in 256-bit
  fixed precision with certified root separation.
- **`beta`:** $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$ is symmetric in
  $(a, b)$, returns NaN at nonpositive integer poles except the finite
  removable limits $B(-m, n) = (-1)^n B(n, m - n + 1)$ ($m \ge n > 0$
  integers, [beta_reflection.md][beta_reflection]), and gives $\pm\infty$ at
  $\pm 0$ paired with a non-pole operand.

### Complex notes

- **Symmetries and axes:** Every complex Eulerian function commutes with
  conjugation bit for bit and matches the real kernel on the real axis (with
  imaginary part $\pm\pi\lfloor x\rfloor$ for `lgamma` at $x < 0$, and NaN at
  real nonpositive integer poles of `gamma`, `beta`, and even-order
  `polygamma`). `polygamma(z, order)` rounds `order.re` (ties away from zero,
  ignoring `order.im`) for $0 \le n \le 2^{63} - 1$, returning
  $(\mathrm{NaN}, \mathrm{NaN})$ otherwise.
- **Higher-order `polygamma` overflow wedge ($n \ge 16384$):** Occurs when the
  RHP argument $w$ satisfies
  $\tfrac12\sqrt{n + 1} < |w| < 9 + \tfrac{11}{32}(n + 1)$
  ($S_n(w) > 2^{1130} \gg \Omega$). Coordinates where no sign test or evaluator
  certifies the result return NaN ([complex_polygamma_overflow.md][complex_polygamma_overflow],
  [complex_polygamma_fourier.md][complex_polygamma_fourier]):
  - *Right half-plane ($\operatorname{Re} z \ge 1/2$):* covers the near-real
    strip and certifies signed overflow via normalized direct sums (with
    two-word integer powers up to $y/\sqrt{n + 1} \le 32768$ for
    $n + 1 \le 2^{40}$), Euler–Maclaurin (up to 160 terms), sixteenth-order
    steep-angle expansion, and two-word harmonic quadrature.
  - *Reflected wedge ($\operatorname{Re} z < 1/2$):* combines Fourier and
    Hurwitz contributions for $y > \sqrt{n + 1}/2$, two-sided pole sums or
    quarter-line harmonic windows below $n/8 + 9$, regular RHP evaluation on
    pole-free coordinates of integer/half-integer lines, and normalized
    nearest-pole sums at lower heights.
  - *Critical line ($x = 1/2$):* uses the table's Fourier bound for
    $y \ge n/8 + 9$, and Fourier-window sign certification on
    $\sqrt{n + 1}/2 \le y < n/8 + 9$.
- **Mixed magnitudes $S$ off the real axis:**
  - `gamma`: $S = |\Gamma(z)|$ (1216-bit fixed point beyond $(-64, 64)^2$).
  - `lgamma`: principal branch off $(-\infty, 0]$,
    $S = |\ln\Gamma(z)| + |z|(1 + |\ln|z||) + 1$.
  - `digamma`–`polygamma`: sum of magnitudes of upward recurrence poles and
    shifted evaluation (plus reflection terms for $\operatorname{Re} z < 1/2$).
  - `beta`: $S = |B(a, b)|$, symmetric in $(a, b)$, returning $(+0, +0)$ when
    neither $a$ nor $b$ is a real pole while $a + b$ is a nonpositive integer.

---

## Zeta functions

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `zeta` | real | `0.5 + 2^-10` | `0.5 + 2^-3.19` | none | [zeta.md][zeta] |
| `zeta` | complex, real axis | `0.5 + 2^-10` | `0.5 + 2^-3.19` | none | [zeta.md][zeta], [complex_zeta.md][complex_zeta] |
| `zeta` | complex, off axis (outside strip) | `0.5 + 2^-9 ULP(S)` | `0.5 + 2^-3 ULP(S)` | same | [complex_zeta.md][complex_zeta], [complex_zeta_f32.md][complex_zeta_f32], [complex_zeta_series.md][complex_zeta_series], [complex_zeta_rs.md][complex_zeta_rs] |
| `zeta_deriv` | real ($0 \le n \le 2^{63} - 1$) | `0.5 + 2^-9` | `0.5 + 2^-3` | same | [zeta_deriv.md][zeta_deriv], [zeta_deriv_f32.md][zeta_deriv_f32], [zeta_deriv_neg.md][zeta_deriv_neg], [zeta_deriv_cold.md][zeta_deriv_cold], [zeta_deriv_neg_cold.md][zeta_deriv_neg_cold], [zeta_deriv_quad.md][zeta_deriv_quad] |
| `zeta_deriv` | complex, real axis | `0.5 + 2^-9` | `0.5 + 2^-3` | same | [zeta_deriv.md][zeta_deriv], [complex_zeta_deriv.md][complex_zeta_deriv] |
| `zeta_deriv` | complex, off axis (supported) | `0.5 + 2^-6 + 2^-6 ULP(S)` | `0.5 + 2^-2 + 2^-3 ULP(S)` | same | [complex_zeta_deriv.md][complex_zeta_deriv], [complex_zeta_deriv_f32.md][complex_zeta_deriv_f32], [complex_zeta_deriv_fast.md][complex_zeta_deriv_fast], [complex_zeta_deriv_lhp.md][complex_zeta_deriv_lhp], [complex_zeta_deriv_cold.md][complex_zeta_deriv_cold], [complex_zeta_deriv_cauchy.md][complex_zeta_deriv_cauchy], [complex_zeta_deriv_jet.md][complex_zeta_deriv_jet], [complex_zeta_deriv_rs.md][complex_zeta_deriv_rs] |

### Real notes

- **`zeta`:** NaN at $1$ and $-\infty$; $+1$ at $+\infty$ and for $x \ge 54$
  (`f64`) / $x \ge 25$ (`f32`); $-1/2$ at $\pm 0$; $+0$ at negative even
  integers (including $x \le -2^{53}$ in `f64` and $x \le -2^{24}$ in `f32`).
  Non-even operands below $-270$ (`f64`) or $-70$ (`f32`) overflow with the
  exact sign of $\sin(\pi x/2)$. No nonzero real result is subnormal.
- **`zeta_deriv`:** Rounds `order` to nearest integer (ties away from zero) for
  $0 \le n \le 2^{63} - 1$ (NaN otherwise; lossless `i64` forwarding on `Real`,
  `Complex`, `Number`), delegating $n = 0$ to `zeta`. For $n \ge 1$: $x = 1$
  gives $-\infty$ (odd $n$) or NaN (even $n$), $+\infty$ gives $(-1)^n 0$, and
  $-\infty$ gives NaN.
- **Real `zeta_deriv` domain:** All $x \ge 0$ ($0 \le n \le 2^{63} - 1$) and
  $-270 < x < 0$ ($1 \le n \le 600$) meet the bound wherever `Wide` or
  certified `Quad` clears its separation gate. Uncertified real zeros on
  $x < -1$, unseparated far-negative inputs ($x \le -270$, including $n = 1$
  within $2^{-205}$ of a zero), and $n > 600$ outside the pole disk and
  positive peak/Dirichlet domains return NaN.

### Complex notes

- **`zeta`:** Commutes with conjugation bit for bit and matches real `zeta` on
  the real axis (keeping imaginary $\pm 0$; returning $(\mathrm{NaN}, \mathrm{NaN})$
  when real `zeta` is NaN). $+\infty + iy$ (non-NaN $y$) gives $(1, \pm 0)$;
  $-\infty + iy$, finite $x \pm i\infty$, and the uncomputable critical strip
  $-6 < \operatorname{Re} z < 7$, $|\operatorname{Im} z| > 2^{28}$ return
  $(\mathrm{NaN}, \mathrm{NaN})$. Off the axis, $S = 1$ (Re) and $2^{-x}$ (Im)
  for $x \ge 55$; $S = |\zeta(z)| + \sum_{k=1}^{N} k^{-x}$ (plus
  $|\chi(z)|\sum_{k=1}^{N} k^{x-1}$ for $y > 256$) on $-1/2 \le x < 55$; and
  $S(z) = |\chi(z)|S(1 - \bar z)$ for $x < -1/2$.
- **`zeta_deriv`:** Rounds $\operatorname{Re}(\text{order})$ (ties away from
  zero, ignoring $\operatorname{Im}(\text{order})$) for $0 \le n \le 2^{63} - 1$,
  delegates $n = 0$ to complex `zeta`, commutes with conjugation bit for bit,
  and matches real `zeta_deriv` on the real axis. For $n \ge 1$, $+\infty + iy$
  (finite $y$) gives $((-1)^n 0, 0 \cdot \operatorname{sgn}(y))$ and other
  nonfinite inputs give $(\mathrm{NaN}, \mathrm{NaN})$. Off the axis,
  $S = \max(|\operatorname{Re}\zeta^{(n)}(z)|, |\operatorname{Im}\zeta^{(n)}(z)|)$;
  complex Dirichlet tails round each component independently after phase
  application (shifted Dirichlet window certifies overflow signs for
  $n \ge 50000$, $n/x \le 8.8$).
- **Acceptance gates:** Uncertified inputs return NaN (componentwise for
  overflow/pole minor components, $(\mathrm{NaN}, \mathrm{NaN})$ otherwise):
  high-$|y|$ strip ($|y| > 2^{28}$, $|x| < 23.5 + 0.7n$), $n > 600$ outside
  pole/peak/Dirichlet domains, unshifted Dirichlet sums cancelling past
  $2^{24}$, failed LHP jets ($x \le -270$ or $|y| > 2^{28}$), or when all
  applicable stages (Euler–Maclaurin jets, Riemann–Siegel, tiny-$y$
  linearization, four-gate Saddle-Radius Cauchy) reject. Binary32 has a wider
  target allowance and may return a certified finite value where binary64
  returns $(\mathrm{NaN}, \mathrm{NaN})$.

---

## Elliptic integrals

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `elliptic_k` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [elliptic.md][elliptic] |
| `elliptic_e` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [elliptic.md][elliptic] |

- Complete elliptic integrals $K(m)$ and $E(m)$ with parameter $m = k^2 \le 1$:
  NaN for $m > 1$ and $+\infty$, $K(1) = +\infty$, $E(1) = 1$,
  $K(\pm 0) = E(\pm 0) = \operatorname{RN}(\pi/2)$, $K(-\infty) = +0$, and
  $E(-\infty) = +\infty$. No finite in-domain operand overflows or produces a
  subnormal result in either format.

---

## Lambert W

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `lambert_w` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [lambert.md][lambert] |

- Real branches $W_{0}$ ($x \in [-1/e, \infty)$) and $W_{-1}$ ($x \in [-1/e, 0)$)
  solving $we^{w} = x$. Branch rounds to nearest integer (ties away from zero);
  branches outside $\lbrace -1, 0\rbrace$, NaN, and $x < -1/e$ (including
  $-\operatorname{RN}(1/e)$ in both formats) return NaN. On $W_{0}$,
  $+\infty \mapsto +\infty$ and $\pm 0 \mapsto \pm 0$; on $W_{-1}$,
  $\pm 0 \mapsto -\infty$ and $x > 0$ returns NaN.

---

## Orthogonal polynomials

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `hermite` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [hermite.md][hermite], [hermite_continuous.md][hermite_continuous], [hermite_saddle.md][hermite_saddle], [hermite_cold.md][hermite_cold] |
| `assoc_legendre` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [legendre.md][legendre], [legendre_math.md][legendre_math], [legendre_continuous.md][legendre_continuous], [legendre_quad.md][legendre_quad] |

- **`hermite` ($H_{\nu}(x)$):** Continuous degree $\nu$ and real $x$, reducing
  to physicists' Hermite polynomials at nonnegative integers. NaN or nonfinite
  $\nu$ gives NaN; $H_0(x) = 1$ (non-NaN $x$); $H_1(x) = 2x$; at $x = \pm 0$,
  odd positive integer degrees $2k + 1$ give $\operatorname{copysign}(0, (-1)^k x)$.
  Unresolved overflow signs inside the high-degree oscillatory strips
  ($\nu > 512$ with $|x| < \sqrt{2\nu + 3}$, or non-integer $\nu > 280$ with
  $-2\sqrt{\nu} < x < 0$) return NaN.
- **`assoc_legendre` ($P_{\nu}^{\mu}(x)$):** Ferrers function on $[-1, 1]$ with
  Condon–Shortley phase (DLMF 14.3.1) and symmetry
  $P_{-\nu - 1}^{\mu}(x) = P_{\nu}^{\mu}(x)$ (DLMF 14.9.5). NaN, nonfinite
  $\nu$/$\mu$, or $|x| > 1$ returns NaN; integers with $m > n$ vanish
  identically; endpoints $x = \pm 1$ and $x = 0$ follow DLMF 14.8.1–14.8.2,
  14.9.8/14.9.10, and 14.5.1 for all finite $\nu, \mu$.
- **Associated Legendre domain gate:** Proved for $|\nu'|, |\mu| \le 512$,
  $\nu' \in (512, 2^{36}]$ with $|\mu| \le 64$ on the Hobson and near-endpoint
  hypergeometric regimes, $\nu' \in \lbrace 0, 1\rbrace$, and strict underflow
  on $x > 0, \mu \le -180$; returns NaN outside this gate.

---

## Bessel functions

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `bessel_j` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [bessel.md][bessel], [bessel_math.md][bessel_math], [bessel_zero_one.md][bessel_zero_one], [bessel_ordinary.md][bessel_ordinary], [bessel_quad.md][bessel_quad] |
| `bessel_y` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [bessel.md][bessel], [bessel_math.md][bessel_math], [bessel_zero_one.md][bessel_zero_one], [bessel_ordinary.md][bessel_ordinary], [bessel_quad.md][bessel_quad] |
| `bessel_i` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [bessel.md][bessel], [bessel_math.md][bessel_math], [bessel_zero_one.md][bessel_zero_one], [bessel_modified.md][bessel_modified] |
| `bessel_k` | real | `0.5 + 2^-18` | `0.5 + 2^-7` | same | [bessel.md][bessel], [bessel_math.md][bessel_math], [bessel_zero_one.md][bessel_zero_one], [bessel_modified.md][bessel_modified] |

### Special values and proved domains

Any NaN operand or nonfinite $\nu$ returns NaN. For finite real $\nu$ (DLMF
Chapter 10):

| Function | At $x = \pm 0$ | At $x < 0$ | At $x = +\infty$ | At $x = -\infty$ |
|---|---|---|---|---|
| `bessel_j` | $1$ ($\nu = 0$), $\operatorname{copysign}(0, \operatorname{sgn}(n)x)$ (odd int), $+0$ (even int or $\nu > 0$), $\operatorname{sgn}(\Gamma(\nu + 1))\infty$ ($\nu < 0$ non-int) | $(-1)^n J_n(-x)$ (int $n$), else NaN | $+0$ | $+0$ (int $n$), else NaN |
| `bessel_y` | $-\infty$ ($\nu \ge 0$), $+0$ (neg. half-int), $-\operatorname{sgn}(\cos(\pi\nu))\infty$ (other $\nu < 0$) | NaN | $+0$ | NaN |
| `bessel_i` | $1$ ($\nu = 0$), $\pm 0$ (odd int), $+0$ (even int or $\nu > 0$), $\operatorname{sgn}(\Gamma(\nu + 1))\infty$ ($\nu < 0$ non-int) | $(-1)^n I_n(-x)$ (int $n$), else NaN | $+\infty$ | $(-1)^n\infty$ (int $n$), else NaN |
| `bessel_k` | $+\infty$ | NaN | $+0$ | NaN |

- **`bessel_i`, `bessel_k`:** Full real domain ($x > 0$ and all finite $\nu$;
  plus $x < 0$ for integer $\nu$ on $I_n$) with $K_{-\nu} = K_{\nu}$ and
  $I_{-n} = I_n$, returning NaN only if negative non-integer $I_{-\alpha}$
  cancels past 190 bits in 256-bit `Quad`.
- **`bessel_j`, `bessel_y`:** All $|\nu| \le 512$ and finite $x > 0$ up to
  `f64::MAX`, plus $|\nu| > 512$ where Olver's Hankel bound converges or Debye
  certifies $J_{\nu} \to +0$ and $Y_{\nu} \to -\infty$; unresolved high-order
  turning points and zeros cancelling past 190 bits in 256-bit `Quad` return
  NaN.

---

## Rounding

| Function | Scope | Narrow (`f32`) | Wide (`f64`) | Wide subnormal | Proof |
|---|---|---|---|---|---|
| `floor`, `ceil`, `round`, `trunc`, `fract` | real | `0` | `0` | same | [rounding.md][rounding] |
| `floor`, `ceil`, `round`, `trunc`, `fract` | complex | `0` | `0` | same | [rounding.md][rounding] |

- `floor`, `ceil`, `round`, and `trunc` preserve zeros, infinities, and NaN;
  `fract` is $x - \operatorname{trunc}(x)$ (NaN at $\pm\infty$).
- Complex rounding applies the real function to each component.

<!-- Proof links -->
[arcsine]: ../src/functions/logic/circular/arcsine.md
[arctangent]: ../src/functions/logic/circular/arctangent.md
[area_sine]: ../src/functions/logic/area/area_sine.md
[area_tangent]: ../src/functions/logic/area/area_tangent.md
[bessel]: ../src/functions/logic/bessel/bessel.md
[bessel_math]: ../src/functions/logic/bessel/bessel_math.md
[bessel_modified]: ../src/functions/logic/bessel/bessel_modified.md
[bessel_ordinary]: ../src/functions/logic/bessel/bessel_ordinary.md
[bessel_quad]: ../src/functions/logic/bessel/bessel_quad.md
[bessel_zero_one]: ../src/functions/logic/bessel/bessel_zero_one.md
[beta]: ../src/functions/logic/eulerian/beta/beta.md
[beta_reflection]: ../src/functions/logic/eulerian/beta/beta_reflection.md
[cbrt]: ../src/functions/logic/algebraic/cbrt.md
[complex_area_sine]: ../src/functions/logic/area/complex_area_sine.md
[complex_area_tangent]: ../src/functions/logic/area/complex_area_tangent.md
[complex_base]: ../src/functions/logic/logarithm/complex_base.md
[complex_bearing]: ../src/functions/logic/logarithm/complex_bearing.md
[complex_beta]: ../src/functions/logic/eulerian/beta/complex_beta.md
[complex_beta_series]: ../src/functions/logic/eulerian/beta/complex_beta_series.md
[complex_binary32]: ../src/functions/logic/logarithm/complex_binary32.md
[complex_error]: ../src/functions/logic/error/complex_error.md
[complex_fused]: ../src/functions/logic/shared/complex_fused.md
[complex_gamma]: ../src/functions/logic/eulerian/gamma/complex_gamma.md
[complex_gamma_series]: ../src/functions/logic/eulerian/gamma/complex_gamma_series.md
[complex_hyperbolic]: ../src/functions/logic/hyperbolic/complex_hyperbolic.md
[complex_hypot]: ../src/functions/logic/algebraic/complex_hypot.md
[complex_narrow]: ../src/functions/logic/eulerian/complex_narrow.md
[complex_polygamma]: ../src/functions/logic/eulerian/polygamma/complex_polygamma.md
[complex_polygamma_fourier]: ../src/functions/logic/eulerian/polygamma_higher/complex_polygamma_fourier.md
[complex_polygamma_higher]: ../src/functions/logic/eulerian/polygamma_higher/complex_polygamma_higher.md
[complex_polygamma_higher_cold]: ../src/functions/logic/eulerian/polygamma_higher/complex_polygamma_higher_cold.md
[complex_polygamma_higher_wide]: ../src/functions/logic/eulerian/polygamma_higher/complex_polygamma_higher_wide.md
[complex_polygamma_overflow]: ../src/functions/logic/eulerian/polygamma_higher/complex_polygamma_overflow.md
[complex_polygamma_series]: ../src/functions/logic/eulerian/polygamma/complex_polygamma_series.md
[complex_polygamma_steep]: ../src/functions/logic/eulerian/polygamma_higher/complex_polygamma_steep.md
[complex_power]: ../src/functions/logic/exponential/complex_power.md
[complex_power_fixed]: ../src/functions/logic/exponential/complex_power_fixed.md
[complex_power_wide]: ../src/functions/logic/exponential/complex_power_wide.md
[complex_sinc]: ../src/functions/logic/hyperbolic/complex_sinc.md
[complex_zeta]: ../src/functions/logic/zeta/zeta/complex_zeta.md
[complex_zeta_deriv]: ../src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv.md
[complex_zeta_deriv_cauchy]: ../src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_cauchy.md
[complex_zeta_deriv_cold]: ../src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_cold.md
[complex_zeta_deriv_f32]: ../src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_f32.md
[complex_zeta_deriv_fast]: ../src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_fast.md
[complex_zeta_deriv_jet]: ../src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_jet.md
[complex_zeta_deriv_lhp]: ../src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_lhp.md
[complex_zeta_deriv_rs]: ../src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_rs.md
[complex_zeta_f32]: ../src/functions/logic/zeta/zeta/complex_zeta_f32.md
[complex_zeta_rs]: ../src/functions/logic/zeta/zeta/complex_zeta_rs.md
[complex_zeta_series]: ../src/functions/logic/zeta/zeta/complex_zeta_series.md
[dawson]: ../src/functions/logic/error/dawson.md
[elliptic]: ../src/functions/logic/elliptic/elliptic.md
[erf]: ../src/functions/logic/error/erf.md
[exp]: ../src/functions/logic/exponential/exp.md
[exp_complex]: ../src/functions/logic/exponential/complex.md
[faddeeva]: ../src/functions/logic/error/faddeeva.md
[faddeeva_narrow]: ../src/functions/logic/error/faddeeva_narrow.md
[faddeeva_series]: ../src/functions/logic/error/faddeeva_series.md
[faddeeva_wide]: ../src/functions/logic/error/faddeeva_wide.md
[fused]: ../src/functions/logic/shared/fused.md
[gamma]: ../src/functions/logic/eulerian/gamma/gamma.md
[gamma_reflection]: ../src/functions/logic/eulerian/gamma/gamma_reflection.md
[half_turns]: ../src/functions/logic/circular/half_turns.md
[hermite]: ../src/functions/logic/orthogonal/hermite/hermite.md
[hermite_cold]: ../src/functions/logic/orthogonal/hermite/hermite_cold.md
[hermite_continuous]: ../src/functions/logic/orthogonal/hermite/hermite_continuous.md
[hermite_saddle]: ../src/functions/logic/orthogonal/hermite/hermite_saddle.md
[lambert]: ../src/functions/logic/lambert/lambert.md
[legendre]: ../src/functions/logic/orthogonal/legendre/legendre.md
[legendre_continuous]: ../src/functions/logic/orthogonal/legendre/legendre_continuous.md
[legendre_math]: ../src/functions/logic/orthogonal/legendre/legendre_math.md
[legendre_quad]: ../src/functions/logic/orthogonal/legendre/legendre_quad.md
[log]: ../src/functions/logic/logarithm/log.md
[log_complex]: ../src/functions/logic/logarithm/complex.md
[minus_one]: ../src/functions/logic/exponential/minus_one.md
[norm]: ../src/functions/logic/algebraic/norm.md
[polygamma]: ../src/functions/logic/eulerian/polygamma/polygamma.md
[polygamma_higher]: ../src/functions/logic/eulerian/polygamma_higher/polygamma_higher.md
[polygamma_higher_cold]: ../src/functions/logic/eulerian/polygamma_higher/polygamma_higher_cold.md
[polygamma_higher_reflection]: ../src/functions/logic/eulerian/polygamma_higher/polygamma_higher_reflection.md
[polygamma_reflection]: ../src/functions/logic/eulerian/polygamma/polygamma_reflection.md
[pow]: ../src/functions/logic/exponential/pow.md
[product]: ../src/functions/logic/shared/product.md
[quotient]: ../src/functions/logic/shared/quotient.md
[reduction]: ../src/functions/logic/circular/reduction.md
[root]: ../src/functions/logic/shared/root.md
[rounding]: ../src/functions/logic/shared/rounding.md
[sine]: ../src/functions/logic/circular/sine.md
[sinh]: ../src/functions/logic/hyperbolic/sinh.md
[tangent]: ../src/functions/logic/hyperbolic/tangent.md
[zeta]: ../src/functions/logic/zeta/zeta/zeta.md
[zeta_deriv]: ../src/functions/logic/zeta/zeta_deriv/zeta_deriv.md
[zeta_deriv_cold]: ../src/functions/logic/zeta/zeta_deriv/zeta_deriv_cold.md
[zeta_deriv_f32]: ../src/functions/logic/zeta/zeta_deriv/zeta_deriv_f32.md
[zeta_deriv_neg]: ../src/functions/logic/zeta/zeta_deriv/zeta_deriv_neg.md
[zeta_deriv_neg_cold]: ../src/functions/logic/zeta/zeta_deriv/zeta_deriv_neg_cold.md
[zeta_deriv_quad]: ../src/functions/logic/zeta/zeta_deriv/zeta_deriv_quad.md
