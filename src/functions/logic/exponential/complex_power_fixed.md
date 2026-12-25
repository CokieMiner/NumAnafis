# Complex powers: fixed point

The notation, the special values, and the error measure are those of
`complex_power.md`: errors are in ulps of the exact value per component
(`multiplier.md` notation, $u = 2^{-53}$), $S = |z^w| = e^{A}$, and the
binary64 operations are generic over `M: Multiplier` (`Fma` or `Dekker`,
bounded by `Dekker`). `complex_power_fixed.py` generates the
tables and certifies the error sums below, with the evaluation model of
`complex_power.py`.

| Operands | binary64 |
|---|---|
| finite $z \ne 0$ with $y \ge +0$, finite $w$ | $\le 0.5$ ULP $+ 2^{-4}$ ULP($S$); subnormal components $\le 0.75$ ULP $+ 2^{-4}$ ULP($S$) |

`complex_power_wide.md` passes the operands where the terms of the exponent
exceed $2^{36}$; the bound holds for every operand above. The same kernel,
`FixedPower`, evaluates

$$
\exp\Biggl(\sum_{j}\sum_{k} w_{jk}\ln z_{j} + \sum_{l} 2^{\sigma_{l}}v_{l}\Biggr)
$$

for finite nonzero double-word bases
$z_{j} = 2^{s_{j}}((x_{j} + x_{j, l}) + i(y_{j} + y_{j, l}))$ with
$|s_{j}| \le 1075$ (the angle negated for $y_{j} < 0$), finite factors $w_{jk}$,
and scaled additive terms $2^{\sigma_{l}}(a_{l} + ib_{l})$, with at most $24$
complex logarithm factors and $600$ additive terms (the complex gamma and beta
kernels).

The scaled additive components have magnitude below $2^{1024}$. The bound is
the same, with $S$ the modulus of that exponential. `FixedPower::exponential_wide`
returns the unrounded `[Wide; 2]` components before the final binary64 rounding
via `Power::reduce_sum` on $|A| < 1000$ (saturating the `Wide` exponent to
$\pm 2048$ beyond), retaining $> 80$ bits per component for callers that sum
multiple terms before rounding once.

## Fixed-point inputs (`fixed_arithmetic.md`)

`FixedWord` (`fixed_arithmetic.md`) supplies the 20-word ($\nu = 2^{-1216}$)
and 88-word ($2^{-4544}$) fixed-point arithmetic, $\Lambda = \ln|z|/\pi$
(main part $\Lambda_{0}$ within $2189.17\nu$, separated tail $\Lambda_{1}2^{\tau}$
within $\nu$), and $\Theta = \arg z/\pi = q/2 + (-1)^{s}\delta\cdot 2^{\sigma}$
(exact half-turn multiple $q \in \lbrace 0, 1, 2\rbrace$ and acute displacement
within $64.88\nu$, keeping full relative precision down to $2^{-2150}$).

## Exponent and near-quarter evaluation

Products with $c$ and $d$ (including exact $q/2$ via `ONE` at shift $q - 2$ for
$q \in \lbrace 1, 2 \rbrace$) and scaled terms $2^{\sigma_{l}}a_{l}/\pi$,
$2^{\sigma_{l}}b_{l}/\pi$ accumulate into 88-word windows (`INT_WORD = 16`,
range $2^{1088}$, fractional unit $2^{-4544}$). Since $|\Lambda_{0}| < 2^{10}$
and all angle and tail factors are at most one in magnitude, even the sum of
the absolute magnitudes of all products fits the signed window. The sums are
exact on the grid after each product has been shifted into place, so the order
does not matter.

Each factor contributes one $\Lambda$ and one $\Theta$ per window, with at most
four shifts. The separated $\Lambda_{1}2^{\tau}$ contributes less than $\nu$
of additional error: the normalized quotient and its square cost less than
$3000\nu$ before the shift $\tau \le -1163$, and the neglected quartic is
below $2^{-2320}$. Each additive term contributes only the error of the row of
$1/\pi$ (below $\nu$ times the magnitude of the scaled component) and one
shift. With the stated counts and component magnitudes, both windows stay
within $2^{-173.9}$ of $A/\pi$ and $B/\pi$.

- **Near a multiple of $\pi/2$ (`quarter_parts`, $|B/\pi - q/2| \le 2^{-58}$):**
  The major component has $|\cos(\pi\Delta) - 1| = \tfrac{1}{2}(\pi\Delta)^2 < 2^{-113}$,
  evaluated directly by `Power::cold_product` at $\pm 1$. For the minor
  component, if $\Delta = 0$ it is $+0$; otherwise the top 127 bits of $|\Delta|$
  form $\sin(\pi\Delta) = \pi\Delta$ in `Wide` (truncation $|\pi\Delta|^3/6 < 2^{-113}|\pi\Delta|$),
  its exponent $e_{\sin}\ln 2/\pi$ is accumulated into $A/\pi$, and
  `Power::cold_product` evaluates $e^{A + e_{\sin}\ln 2}\cdot(2^{-e_{\sin}}\sin B)$,
  preserving exact infinity signs when $e^{A}$ overflows and full precision when
  $e^{A}$ overflows while the minor component is finite.
- **General angle ($|B/\pi - q/2| > 2^{-58}$):** The real exponent $A$ is
  extracted within $2^{-82.41}$ (clamping $|A/\pi| \ge 2^{20}$ to $\pm 2^{24}$,
  safe since both $|\cos B|$ and $|\sin B|$ exceed $\sin(2^{-58}\pi) > 2^{-57}$;
  callers needing the unclamped magnitude across the full 1088-bit integer
  window use `real_exponent_wide`), `turns` reduces $B$ modulo $2\pi$ within
  $2^{-108.88}$, and `Angle::sine_cosine` with `Power::cold_product` yields
  $0.5$ ULP $+ 2^{-4.43}$ ULP($S$) ($0.75$ ULP $+ 2^{-4}$ ULP($S$) for
  subnormal components).

## Auxiliary extractors and scaled accumulation

- **Real exponent extraction (`real_exponent`):** For $|A| \le 1$, extracting
  $A/\pi$ uses the top two fractional limbs of the window; truncation below
  those limbs and rounding the second limb contribute at most $2^{-128} + 2^{-118}$
  in $A/\pi$ (since the fractional part of the second limb is below one).
  Multiplying by $\pi$ and rounding the high word gives absolute error below
  $2u|A| + 2^{-116}$. Larger exponents saturate with the correct sign.
- **Phase quadrant reduction (`phase_quadrant`):** `turns` returns the nearest
  grid multiple of $\pi/64$ and its residual. Subtracting the nearest quarter
  turn from the grid index before multiplying by the two-word $\pi$ leaves at
  most 16 grid steps plus at most half a step, giving magnitude at most
  $33\pi/128$ before rounding; the two-word product and sum, the error of
  $\pi$, and the residual error contribute less than $2^{-100}$ radians.
- **$\pi$-scaled accumulation (`pi_scaled`):** Accumulating $a + ib$ against
  $C = 1$ (`ONE`) is exact on the $2^{-4544}$ window whenever the product lies
  within the 1088-bit integer range, contributing zero rounding error to
  $A/\pi$ and $B/\pi$. Accumulating against a 20-word table constant $C$
  truncated at $2^{-1216}$ contributes at most $(|a| + |b|)\cdot 2^{-1216}$ per
  call, matching the budget of `term`.
