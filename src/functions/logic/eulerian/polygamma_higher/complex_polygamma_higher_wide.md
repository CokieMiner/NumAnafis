# Binary32 fast path and wide-exponent evaluation for higher-order complex polygamma

Errors are in ulps of the exact value per component (`multiplier.md` notation,
$u = 2^{-53}$, $u_{32} = 2^{-24}$), for both multipliers. This file proves the
binary32 fast path ($3 \le n \le 35$), the wide-exponent complex evaluator
across $3 \le n \le 320$, the bridged Hurwitz unit factor across
$321 \le n < 16384$, and the 32-term complex Euler–Maclaurin polynomial across
$3 \le n \le 2^{63} - 1$. Constants, remainders, and error sums are certified
in `complex_polygamma_higher.py`.

| Component | Scope | Accuracy |
|---|---|---|
| Binary32 fast path | binary32, $3 \le n \le 35$, $(-64, 64) \times [2^{-20}, 64)$ | $\le 0.5$ ULP $+ 2^{-6}$ ULP($S_{n}$) |
| Wide-exponent evaluator | $y > 0$, all finite $x$, $3 \le n \le 320$ | $\le 0.5$ ULP $+ 2^{-4}$ ULP($S_{n}$); subnormal $\le 0.75$ ULP $+ 2^{-4}$ ULP($S_{n}$) |
| Fourier harmonic window (`q_window_wide`) | $3 \le n < 16384$, $y > \tfrac{1}{2}\sqrt{n + 1}$ | $> 85$ bits of $T_{n}(g + iy)$ in `Wide` |
| Bridged unit factor (`bridged_complex_unit`) | $321 \le n < 16384$, $x \ge 1/2$, $\vert z\vert < R_{n}$ | $> 85$ bits of $U$ in `Wide` |
| 32-term Euler–Maclaurin (`complex_em`) | $3 \le n \le 2^{63} - 1$, $x \ge 1/2$, $\vert z\vert \ge R_{n}$ | relative error $\le 2^{-65}$ in double words |

## Single-word binary64 fast path for binary32

For $3 \le n \le 35$, $2^{-20} \le y < 64$, and $|x| < 64$ ($x = 0$ or
$|x| \ge 2^{-20}$, away from $|g|, y < 2^{-14}$), the binary32 fast path
evaluates in single-word binary64:

- $x \ge 1/2$ (`positive_fast32`): batch-inverts $|z + k|^2$ up to
  the squared binary32 cutoff in `POLYGAMMA_HIGHER_EM` ($M \le 23$) with
  one division and evaluates the 10-term Euler–Maclaurin polynomial from
  `complex_polygamma_higher.md` by single-word Horner evaluation.
- $-1/2 < x < 1/2$: adds `positive_fast32(1 + x, y, n)` and $(-1)^{n + 1}n!z^{-s}$.
- $x \le -1/2$: combines $(-1)^{n}\overline{\psi^{(n)}(1 - x + iy)}$ with either
  the 2-term Fourier $q$-series $q(1 + 2^{n}q)$ (`q_term_fast32`, $y \ge 2 + 0.08 n$,
  truncation $\le 2^{-31.5}$) or the right-half-plane split ($y < 2 + 0.08 n$,
  with 1-call shortcuts at $g = 0$ and $|g| = 1/2$).

In the polynomial, each complex Horner step contributes at most $6u$ times
the sum of the magnitudes of the multiplied value and the added coefficient.
Shifted coordinates are exact in binary64. Squared moduli, prefix products,
division, and the reverse pass give each reciprocal norm error below $56u$
relative to its exact norm. At most $36$ factors propagate this error in a
power. The degree-weighted coefficient sum $\sum_{j=1}^{10}j|c_{j}t^{j}|$
is below $1/4$, $|n/(2w)|<1$, and the exact bracket magnitude exceeds $3/4$.
These bound the propagated error from the reciprocal in the bracket, in
addition to the error of its Horner steps. Complex multiplication, the
bracket, accumulation and reconstruction fit with the power error within
$4096u$ of the term magnitudes. The conversion to the
published mixed magnitude in `complex_polygamma_higher.md` bounds the fast
arithmetic scale by $64S_{n}$ and the multiplier of the absolute bracket
remainder by $7S_{n}/2$. Values with $|v| \ge 3 \cdot 10^{38}$ fall back to
binary64; kept outputs narrow once.

## Wide-exponent evaluation ($3 \le n \le 320$) and Euler–Maclaurin

### 32-term complex Euler–Maclaurin ($3 \le n \le 2^{63} - 1$, $|z| \ge R_{n} = 9 + \tfrac{11}{32}s$)

Scaling $z = a + a_{l} + iy$ and $n + 2j$ by $2^{-e}$ where
$e = \lfloor\log_{2}\max(|a|, y)\rfloor$ keeps every term normal and loads
`POLYGAMMA_HIGHER_INV_TWO_PI` without division. Over $\theta \in [0, \pi/2]$ at
$|z| = R_{n}$, `complex_polygamma_higher.py` certifies $|E_{32}(n, z)| > 1.001$
and relative truncation $\le 2^{-65.5}$.

### Moderate orders ($3 \le n \le 320$) and harmonic window ($3 \le n < 16384$)

`q_window_wide` reduces $-2\pi y = m\ln 2 + r$ with 3-word constants
`TWO_PI_TRIPLE` ($< 2^{-160}$) and `POLYGAMMA_HIGHER_LN2` ($< 2^{-149}$, exact
$m\ell_{0}$ for $|m| < 2^{17}$) and evaluates either harmonics
$k \in \lbrace 1, 2\rbrace$ ($y \ge 0.111n + 9$, covering quarter-integer lines
$|g| = 1/4$ with tail $< 2^{-81}$) or the Gaussian harmonic window
$k \in [\max(1, k_{0} - 6), k_{0} + 7]$ around
$k_{0} = \max(1, \operatorname{round}(n/(2\pi y)))$ ($y > \tfrac{1}{2}\sqrt{n + 1}$,
where $n / k_{0}^{2} \approx (2\pi y)^{2} / n > \pi^{2}$ bounds the omitted
harmonics below $2^{-120}$ of the peak, `complex_polygamma_higher.py`).
`complex_wide_complete` combines this with right-half-plane shifts,
nonpositive-integer pole lines, and the 3-piece split ($y < \tfrac{1}{8}n + 9$)
in `Wide` pairs with one `Wide::round` per component.

### Bridged complex unit factor ($321 \le n < 16384$, $|z| < R_{n}$)

`bridged_complex_unit` evaluates

$$
U = 1 + \sum_{k = 1}^{M - 1}\left(\frac{z}{z + k}\right)^{s} + \left(\frac{z}{z + M}\right)^{s}\frac{z + M}{n}E_{32}(n, z + M) \qquad (M \le 5641)
$$

in `Wide` pairs, retaining $> 85$ bits of $U$ for `FixedPower::exponential_wide`.
