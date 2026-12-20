# Cold paths and shared building blocks for higher-order polygamma

Errors are in ulps of the exact value (`multiplier.md` notation, $u = 2^{-53}$),
for both multipliers. This file proves `polygamma_higher_cold.rs`, which holds
the cold paths of `polygamma_higher.rs` ($3 \le n \le 2^{63} - 1$) and the
double-word / `Wide` factorial and power helpers shared with
`complex_polygamma_higher.rs`. `polygamma_higher.py` certifies the constants,
truncation remainders, and error sums (`polygamma_higher.md`).

| Component | Hypotheses | Accuracy |
|---|---|---|
| `double_product_norm`, `pow6_norm` | normalized double words, $3 \le p \le 36$ | $4u^2$ (`Fma`) / $6u^2$ (`Dekker`) per product |
| `factorial_exact` | $2 \le k \le 35$ | exact ($k! = F_{h} + F_{l}$) |
| `positive_complete` | $x \ge 1/2$, $3 \le n \le 2^{63} - 1$ | $\le 0.5 + 2^{-5}$ ULP, including subnormals |
| `scaled_positive_complete` | $322 \le n \le 2^{63}$, $x\ge1/2$, binary64 $y>0$ | $\le 0.5 + 2^{-5}$ ULP for finite results, including subnormals |
| `reflection_complete` | $-2^{52} < x < -1/4$, $3 \le n \le 155$ | $\le 0.5 + 2^{-10}$ ULP (odd $n$), $\le 0.5 + 2^{-6}$ ULP (even $n \le 34$), $\le 0.5 + 2^{-8}$ ULP (even $n \ge 36$) |

Here $s = n + 1$ and $e_{z} = \lfloor\log_{2} z\rfloor$.

## Exact integer and scaled double-word helpers

- **`split_u64(v)`:** Splits any $v < 2^{64}$ into $v_{h} = 2^{32}\lfloor v/2^{32}\rfloor$
  and $v_{l} = v \bmod 2^{32}$. Each part has at most 32 significant bits, so
  both are exact binary64 values with $v_{h} + v_{l} = v$.
- **`scaled_u128_pair(v, shift)`:** For $v < 2^{65}$, splits $v$ into three exact
  32-bit limbs $(v_{2}, v_{1}, v_{0})$ scaled by $2^{64 + \sigma}$,
  $2^{32 + \sigma}$, $2^{\sigma}$ and sums them via cascaded `TwoSum` and `Fast2Sum`.
  In `em32_pair`, $z \ge \tfrac{11}{32}s + 9$ gives $n + 64 < 3\cdot 2^{e_{z}}$,
  so with $\sigma = -e_{z}$ every limb stays normal and bounded below $4$,
  giving relative error $\le 2u^2$.

## Cold positive and reflection evaluation

### Moderate orders ($3 \le n \le 155$)

- `positive_wide` shifts $x + x_{l}$ to $\tfrac{11}{32}s + 9$ in `Wide`
  (retaining separate `i64` binary exponents, immune to intermediate underflow
  or overflow), evaluates `em32_pair` within $2^{-65.5}$ truncation plus
  $128 \cdot 6u^2$ rounding (`polygamma_higher.md`), and multiplies by
  `factorial_wide(n - 1)`.
- `Beta::sin_cos_pi_wide` (`complex_beta_series.md`) folds $|g| \in (0, 1/2]$
  to $r = \min(|g|, 1/2 - |g|) \in [0, 1/4]$, forms $\theta = \pi r \in [0, \pi/4]$
  in double words, and sums 14 Taylor terms of $\sin\theta$ and $\cos\theta$.
  Because $(\pi/4)^{28}/28! < 2^{-105.9}$, both circular values stay within
  $2^{-103}$ relative error, keeping $(\sin\pi|g|)^{-s}$ within
  $156 \cdot 2^{-103} < 2^{-95}$ relative before `cotangent_wide` rounds once
  via `Wide::round`.

### High orders ($n \ge 156$)

#### Below the Euler–Maclaurin cutoff ($x < \tfrac{11}{32}s + 9$, $n < 15000$)

`positive_fixed` computes the positive unit factor $U = z^{s}\zeta(s, z) \in [1, 48)$
in `Wide` along one of two inlined branches. For $x \le 0.35s$ it sums the
direct Hurwitz series (up to 47 terms including the leading one), stopping
early once a term $a_{k_0} = (x/(x + k_{0}))^{s}$ falls below $2^{-70}$. Since
$(0.35s/(0.35s + 46))^{s} < 2^{-137}$ for all $s \ge 157$, the loop always
exits on or before $k_{0} = 46$; by the integral test, the remaining infinite
tail satisfies
$\sum_{k \ge k_{0}} (x/(x + k))^{s} \le a_{k_0}(1 + (x + k_{0})/(s - 1)) < 1.65 \cdot 2^{-70} < 2^{-69.2}$.
For $0.35s < x < \tfrac{11}{32}s + 9$ it shifts at most 9 times to
$a \ge \tfrac{11}{32}s + 9$ and applies the 32-term Euler–Maclaurin
`em32_pair`. `fixed_factorial_scale` then evaluates $\Gamma(s)z^{-s}U$ via
`FixedPower::exponential_wide`.

`scaled_positive_complete` reuses this sum for $s \le 32769$. The propagated
double-word power error is below $2^{-82}$, using at most $s$ copies of the
quotient error and the errors in the power tree. By integration using
$x \le 0.35s$, the decreasing tail starting at the first omitted term is at
most twice that term; if all shifts are taken, the tail from $k = 47$ is
below $2^{-130}$.

Multiplying $U$ by $y$ in `Wide` folds its exponent into
`fixed_factorial_scale` before rounding. For $s \ge 32770$ below the same
threshold, the lower bound $\Gamma(s)x^{-s} > 2^{3098}$ in
`complex_polygamma_overflow.md` proves overflow even after multiplication by
the least positive subnormal. In the Euler–Maclaurin region the same scaling
is applied to the bracket before the factorial scale.

#### Asymptotic regime ($x \ge \tfrac{11}{32}s + 9$)

When $n \ge 1100$ and $x \ge 2s$, Stirling's bound gives

$$
\Gamma(n)x^{-n} \le \sqrt{\frac{2\pi}{n}}\thinspace e^{1/(12n)}\Bigl(\frac{n}{ex}\Bigr)^{n} < (2e)^{-n};
$$

even with $E_{32} < 3$, the magnitude stays below $2^{-1085}$ and rounds to
signed zero.

Otherwise `em32_pair` computes $E_{32}(n, x + x_{l}) \in [1, 3)$ and
`fixed_factorial_scale` evaluates $\Gamma(n)z^{-n}E_{32}$ via
`FixedPower::exponential_wide` (`complex_power_fixed.md`). Because all bases
are positive and all exponents are real, the phase is zero and the real
coordinate equals the magnitude. Saturation at log magnitudes outside
$(-1000, 1000)$ preserves overflow and underflow; inside that interval the
pre-rounding relative error is bounded by the `fixed_rel` budget in
`polygamma_higher.py`. `Wide::round` rounds once on either the normal or
subnormal grid, so clamping at $2^{-1074}$ cannot increase the pre-rounding
error in ULP.
