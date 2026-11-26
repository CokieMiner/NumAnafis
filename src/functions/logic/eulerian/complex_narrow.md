# Single-word binary64 fast paths of binary32 complex Eulerian functions

Errors are in binary32 ulps of the exact value per component (`multiplier.md`
notation, $u = 2^{-53}$, $u_{32} = 2^{-24}$), for both multipliers. Off the
real axis all six functions cancel on curves in the plane, so the bounds are
mixed (`complex_power.md`), with $S = |\Gamma(z)|$ for `gamma`,
$S = |\ln\Gamma(z)| + |z|(1 + |\ln|z||) + 1$ for `lgamma`, $S_{m}(z)$
(`complex_polygamma.md`) for `digamma`, `trigamma`, `tetragamma`, and
$S = |B(a, b)|$ for `beta`. Operands outside the fast windows delegate to the
binary64 kernels of `complex_gamma.md`, `complex_polygamma.md`, and
`complex_beta.md` and narrow once (whose relative and mixed errors below
$2^{-50}$ add less than $2^{-26}$ binary32 ULP). `complex_narrow.py` certifies
the guards, Stieltjes remainders, and error sums.

| Function (binary32) | Fast-path window | Certified bound |
|---|---|---|
| `gamma` | $y \in [2^{-20}, 64)$, $\vert x\vert \in \lbrace 0\rbrace \cup [2^{-20}, 64)$ | $\le 0.5$ ULP $+ 2^{-8}$ ULP($S$) |
| `lgamma` | $y \in [2^{-20}, 2^{20})$, $\vert x\vert \in \lbrace 0\rbrace \cup [2^{-20}, 2^{20})$ | $\le 0.5$ ULP $+ 2^{-9}$ ULP($S$) |
| `digamma` ($m = 0$) | $y \in [2^{-20}, 2^{20})$, $\vert x\vert \in \lbrace 0\rbrace \cup [2^{-20}, 2^{20})$ | $\le 0.5$ ULP $+ 2^{-16}$ ULP($S_{0}$) |
| `trigamma` ($m = 1$) | $y \in [2^{-20}, 2^{20})$, $\vert x\vert \in \lbrace 0\rbrace \cup [2^{-20}, 2^{20})$ | $\le 0.5$ ULP $+ 2^{-16}$ ULP($S_{1}$) |
| `tetragamma` ($m = 2$) | $y \in [2^{-20}, 2^{20})$, $\vert x\vert \in \lbrace 0\rbrace \cup [2^{-20}, 2^{20})$ | $\le 0.5$ ULP $+ 2^{-14}$ ULP($S_{2}$) |
| `beta` | $\vert\operatorname{Im}\vert \in [2^{-14}, 64)$, $\operatorname{Re} \in \lbrace 0\rbrace \cup \pm[2^{-14}, 64)$ | $\le 0.5$ ULP $+ 2^{-7}$ ULP($S$) |

## Exact widening and single-word primitives

Every binary32 operand widens to binary64 with $29$ extra significand bits.
Inside the windows above:

- For $|x| < 2^{20}$, $(x + \text{SHIFT}) - \text{SHIFT}$ gives the exact
  nearest integer $r$, $g = x - r \in [-1/2, 1/2]$ is exact, $1 - x$ is exact
  (since $|x|$ is either $0$ or in $[2^{-20}, 2^{20})$ with $24$-bit
  significand, fitting $45 < 53$ bits), and $x + k$ ($1 \le k \le 8$) is exact.
- For `beta`, all real and imaginary components lie in
  $\lbrace 0\rbrace \cup \pm[2^{-14}, 64)$ (20 exponent binades plus $24$
  significand bits $= 44 < 53$ bits), so $s = a + b = (a_{x} + b_{x}) + i(a_{y} + b_{y})$
  is exact in single-word binary64 without `TwoSum`.
- The single-word binary64 reductions provide:
  - `Reduction::evaluate32` (`log.md`): relative error $\le 2^{-43.06}$;
  - `Power::exponential32` (`exp.md`): relative error $\le 2^{-42.1}$;
  - `Angle::radians_binary32` / `half_turns` with `sine_cosine_binary32`
    (`sine.md`): relative error $\le 2^{-45.06}$ for angles below $2^{18}$;
  - `HyperbolicPair::binary32` (`sinh.md`): relative error $\le 2^{-45.14}$ on
    $\pi y < 32$;
  - `Bearing::inside32` (`arctangent.md`): absolute error $\le 2^{-45.80}$ when
    both components stay in $[2^{-200}, 2^{200})$.

## Truncated Stieltjes series

Both series run on $\lbrace a \ge 8, y \ge 0\rbrace \cup \lbrace a \ge 1/2, y \ge 10\rbrace$:

- **Stirling series:** Sums $c_{0}, \dots, c_{6}$ (`GAMMA_STIRLING`) via two
  four-term Estrin blocks. By Stieltjes's bound (DLMF 5.11.ii),

  $$
  |R_{7}(w)| \le |c_{7}|\thinspace|w|^{-15}\sec^{16}\bigl(\tfrac{1}{2}\arg w\bigr) \le 2^{-47.25}
  $$

  (`complex_narrow.py`).
- **Recurrence product:** Multiplies up to $7$ linear factors $z + k$ in single
  words; if $|\operatorname{Re} P| < 2^{-200}$ or $|\operatorname{Im} P| < 2^{-200}$,
  control falls back to binary64 so `Bearing::inside32` only runs inside its
  valid domain.
- **Polygamma series:** Sums $(z + k)^{-m - 1}$ in single words for up to $8$
  steps and evaluates $a_{1}^{(m)}, \dots, a_{8}^{(m)}$ (`POLYGAMMA_SERIES`)
  by two four-term Estrin blocks. Relative to $|w|^{-m}$ (and $\ln|w|$ for
  $m = 0$), `complex_narrow.py` bounds the Stieltjes remainders after $k = 8$
  by $2^{-49.81}$ ($m = 0$), $2^{-43.96}$ ($m = 1$), and $2^{-39.23}$ ($m = 2$).
- **Reflection cutoffs:** At $y \ge 10$,
  $2e^{-20\pi}/(1 - e^{-20\pi}) < 2^{-89}$, justifying the asymptotic forms of
  $\ln\sin\pi(g + iy)$ and $1/\sin^2\pi(g + iy) = -4q$; at $y \ge 24$,
  $8\pi^3 e^{-48\pi} < 2^{-208}$, so $T_{1}, T_{2}$ vanish in binary32. In
  polygamma, components $\ge 3 \cdot 10^{38}$ near poles fall back to the
  binary64 kernel so overflow decisions near $\Omega_{32}$ are exact.

## Complex exponential and cliff guard

The narrow exponential evaluates $\pm e^{\alpha}(\cos\beta + i\sin\beta)$ for
$|\beta| < 1400 < 2^{18}$:

1. **Normal and subnormal band ($\alpha \in [-106, 126)$):** Evaluates
   `Power::exponential32` at $\alpha$ and multiplies by $\cos\beta$ and
   $\sin\beta$. If either component lies within $10^{31} > 2^{-25.2}\Omega_{32}$
   of the binary32 overflow threshold $\Omega_{32}$ (more than ten times the
   worst relative error of `gamma` and `beta`, certified by
   `complex_narrow.py`), evaluation delegates to the binary64 kernel; otherwise
   narrowing to binary32 rounds once (subnormals included, `product.md`).
2. **Underflow ($\alpha \le -106$) and overflow ($\alpha \ge 126$):** When both
   $|\cos\beta| > 10^{-6}$ and $|\sin\beta| > 10^{-6}$ ($> 1000 \cdot 2^{-45.06}$,
   so both signs agree with the exact trigonometric factors),
   $e^{-106} < 2^{-152}$ rounds both components to binary32 $\pm 0.0$, and
   $e^{126} \cdot 10^{-6} > \Omega_{32}$ overflows both components to binary32
   $\pm\infty$. When either trigonometric factor is $\le 10^{-6}$, evaluation
   delegates to the binary64 kernel.

## Certified bounds

`complex_narrow.py` propagates all single-word errors and divides by
$u_{32} = 2^{-24}$ via the mixed rounding lemma
($0.5$ ULP $+ 1.5\varepsilon/u_{32}$ ULP($S$)):

- `gamma`: $0.5$ ULP $+ 2^{-9.10}$ ULP($S$) $< 0.5$ ULP $+ 2^{-8}$ ULP($S$);
- `lgamma`: $0.5$ ULP $+ 2^{-9.11}$ ULP($S$) $< 0.5$ ULP $+ 2^{-9}$ ULP($S$);
- `digamma`: $0.5$ ULP $+ 2^{-16.99}$ ULP($S_{0}$) $< 0.5$ ULP $+ 2^{-16}$ ULP($S_{0}$);
- `trigamma`: $0.5$ ULP $+ 2^{-16.74}$ ULP($S_{1}$) $< 0.5$ ULP $+ 2^{-16}$ ULP($S_{1}$);
- `tetragamma`: $0.5$ ULP $+ 2^{-14.64}$ ULP($S_{2}$) $< 0.5$ ULP $+ 2^{-14}$ ULP($S_{2}$);
- `beta`: $0.5$ ULP $+ 2^{-7.03}$ ULP($S$) $< 0.5$ ULP $+ 2^{-7}$ ULP($S$).
