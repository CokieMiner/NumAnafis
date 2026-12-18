# Complex Riemann zeta binary32 moderate path

This file proves the single-word binary64 evaluator used for binary32 complex
$\zeta(z)$ on the moderate rectangle $-64 < x < 55$, $0 < y < 64$, for both
multipliers (`Fma` and `Dekker`, $u = 2^{-53}$, $u_{32} = 2^{-24}$). The
reflection factor $\chi(z)$, envelope $F(z)$, and component scale $S(z)$ are
defined in `complex_zeta.md`; every table word and remainder bound is certified
in interval arithmetic by `complex_zeta.py`.

| Format | Moderate rectangle ($-64 < x < 55$, $0 < y < 64$) |
|---|---|
| binary32 (`Fma` / `Dekker`) | $\le 0.5$ ULP $+ 2^{-9}$ ULP($S$) |

## Domain decomposition

Every finite nonzero binary32 operand has $y \ge 2^{-149} \gg 2^{-399}$, so no
subnormal scaling is needed inside the moderate rectangle.

- **Core Goertzel ($-1.5 < x < 16.5$, $0 < y \le 4$):** Evaluates
  $G(z) = (z - 1)\zeta(z)$ via 2-way even/odd single-word Goertzel on $w^{2}$
  around the nearest integer $c \in \lbrace -1, \dots, 16\rbrace$
  (`ZETA_CORE_HI`) with six radius-selected degrees
  $D \in \lbrace 5, 8, 10, 14, 18, 26\rbrace$, then divides by $(x - 1) + iy$
  with $y$ factored outside the imaginary quotient.
- **Direct strip Horner ($-1.5 < x \le 1.5$, $4 < y < 64$):** Evaluates
  $\zeta(z)$ directly via 2-way single-word complex Horner (`ZETA_STRIP_HI`)
  around the nearest of 30 centers $z_{j} = i(5 + 2j)$ with radius-selected
  degrees $D \in [10, 27]$.
- **Direct Dirichlet ($16.5 \le x < 55$, $0 < y < 64$):** Sums
  $\sum_{k = 1}^{N} k^{-z}$ with $N \in \lbrace 3, 5, 7\rbrace$ for
  $x \ge 35, 25, 16.5$, evaluating prime powers via `Power::exponential32`
  (`exp.md`) and `Angle::half_turns` with `Angle::sine_cosine_binary32`
  (`sine.md`), and multiplying into composite indices.
- **Euler–Maclaurin ($1.5 < x < 16.5$, $4 < y < 64$):** Evaluates DLMF 25.2.9
  in single-word binary64 with
  $(N, M) \in \lbrace (6, 15), (9, 11), (12, 16), (18, 23)\rbrace$ for
  $y \le 8, 16, 32, 64$, sharing prime-factored Dirichlet terms with the
  Dirichlet branch.
- **Left half-plane ($-64 < x \le -1.5$, $0 < y < 64$):** Inside the cone
  $y \le 0.35|c|$, evaluates $\ln F(z)$ via 2-way single-word Goertzel
  (`ZETA_LHP_HI`) across four tiers $D \in \lbrace 10, 13, 17, 22\rbrace$
  ($y \le 0.05, 0.15, 0.25, 0.35|c|$) and multiplies by $\sin(\pi z/2)$. Outside
  the cone, evaluates $\zeta(z) = \chi(z)\thinspace\overline{\zeta((1 - x) + iy)}$
  using the right-half-plane evaluator above and `ComplexGamma::right`
  (`complex_gamma.md`).

## Signs, guard bits, and fallback

- **Quarter-turn rotation and conjugation:** Writing $x/2 = k + g$
  ($|g| \le 1/2$) zeros the sine phase at $g = 0$ (an exact multiplication by
  $i$) and $|g| = 1/2$, eliminating phase drift at negative integers. Evaluation
  runs in the upper half-plane and restores the sign bit of $\operatorname{Im} z$
  after narrowing to binary32, preserving $\zeta(\bar z) = \overline{\zeta(z)}$
  bit for bit.
- **Guard bits:** Single-word binary64 evaluation provides 29 guard bits over
  binary32 under both `Fma` and `Dekker`. `Power::exponential32` and
  `Angle::sine_cosine_binary32` supply at least 38 accurate bits on every prime
  term and reflection phase (since $|y\ln p/\pi| < 100$ and
  $|\operatorname{Im}\ln\chi| < 400$ on the moderate rectangle).
- **Fallback:** Real-axis inputs delegate directly to the binary32 real kernel
  (`zeta.md`). Off-axis operands outside $(-64, 55) \times (0, 64)$, or points
  where `ComplexGamma::right` falls back, evaluate the full binary64 kernel
  (`complex_zeta.md`) and narrow once to binary32.

## Error budget and certification

`complex_zeta.py` certifies every binary32 tier truncation, single-word
coefficient rounding, Goertzel and Horner rounding sum, Dirichlet tail, and
Euler–Maclaurin DLMF 25.2.9 remainder in interval arithmetic:

| Path | Domain | Scale basis | Certified pre-rounding bound |
|---|---|---|---|
| Core Goertzel (`ZETA_CORE_HI`) | $x \in (-1.5, 16.5)$, $0 < y \le 4$ | $\vert G(z)\vert$ | $\le 2^{-34.53}$ |
| Direct strip Horner (`ZETA_STRIP_HI`) | $x \in (-1.5, 1.5]$, $4 < y < 64$ | $S(z)$ | $\le 2^{-34.06}$ |
| Left-half-plane cone (`ZETA_LHP_HI`) | $x \in (-64, -1.5]$, $0 < y \le 0.35\vert c\vert$ | $\vert F(z)\vert$ | $\le 2^{-35.05}$ |
| Direct Dirichlet | $16.5 \le x < 55$, $0 < y < 64$ | $1$ | $\le 2^{-48.89}$ |
| Euler–Maclaurin | $1.5 < x < 16.5$, $4 < y < 64$ | $S(z)$ | $\le 2^{-39.13}$ |

Every combined pre-rounding error stays below
$2^{-34}S(z) < 2^{-10}\operatorname{ulp_{32}}(S)$ for both `Fma` and `Dekker`,
giving a final binary32 error well within $0.5$ ULP $+ 2^{-9}$ ULP($S$).
