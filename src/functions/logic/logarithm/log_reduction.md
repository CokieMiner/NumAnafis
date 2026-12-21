# Logarithm table reduction

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `Reduction::new`, `Reduction::word` | Positive binary64 $x$ (normal or subnormal via `word`) | Exact $x = 2^k z$, $z \in [361/512, 361/256)$, exact $r = zv - 1$ with $\vert r\vert \le \rho \le 2^{-7.472}$ |
| `Reduction::new32` | Positive binary64 $x$ | Exact $r = zv - 1$ for $\le 44$-bit significands and on subinterval 75; else $\vert\hat r - r\vert \le (1 + \rho)u$ (`Dekker`) |
| `evaluate`, `evaluate_sum` | Reduced operand, base $b \in \lbrace e, 2, 10\rbrace$ | Unevaluated $(H, T)$ with $\vert T\vert \le \vert H\vert$ for $\log_{b} x$ and $\ln(1 + x)$ (`log.md`) |
| `ln_1p_pair` | Nonnegative double word $t + t_{l}$ | Unevaluated sum for $\ln(1 + t + t_{l})$; for $t \le 2^{-20}$, omits $\le t^4/4 \le 2^{-62}t$ |
| `extended`, `extended_sum` | Reduced operand (base $e$) | Renormalized $(H, T)$ with $H = \operatorname{RN}(H + T)$ via degree-9 polynomial (`pow.md`) |
| `evaluate32`, `ln_1p32` | Reduced operand (`new32`); general binary64 $x > -1$ | Single binary64 approximation narrowed by binary32 kernels (`log.md`); on $\vert x\vert \ge 2^{-9}$, `new32`'s `Dekker` $r$-error adds at most $2^{-43.9}$ relative (negligible beside $2^{-35.10}$) |

`Reduction` (`log_reduction.rs`) reduces positive binary64 operands into
$x = 2^k z$, $zv = 1 + r$, and evaluates $\log_b x$ and $\ln(1 + x)$ in
single-word, unevaluated-sum, and double-word forms (`multiplier.md` notation,
$u = 2^{-53}$). `log.py` generates `tables/logarithm/log.rs` and certifies the
table entries, constants, polynomials, and error sums used in `log.md`,
`pow.md`, and the complex and Eulerian logarithm kernels.

## Reduction

A positive binary64 value has the word $X$. With `OFFSET` the word of
$z_0 = 361/512$ (bit $2^{44}$ set), `Reduction::new` forms:

$$
D = X - \text{OFFSET}\ (\text{wrapping}),\qquad
k = D \gg 52,\qquad
i = (D \gg 45) \bmod 128,
$$

and the word $X - 2^{52}k$ of $z \in [z_0, 2z_0)$, so $x = 2^k z$ exactly.
Subinterval $i$ holds the words from $\text{OFFSET} + 2^{45}i$; subinterval 75
is $[1 - 2^{-9}, 1 + 2^{-8})$, centered on 1 in words.

A subnormal operand enters through `Reduction::word` with the word of $2^{52}x$
minus $52 \cdot 2^{52}$, giving the same $z$ and $k - 52$. Normal operands have
$-1022 \le k \le 1024$, subnormal ones $k \ge -1074$.

### Table and exact $r$

For each subinterval $[a, b)$, with $\rho_i = \max_{z \in [a, b]} |zv - 1|$,
`LOG_TABLE` holds the multiple $v$ of $2^{-8}$ with the least $\rho_i$ among
those with $\rho_i < 2^{-7}$ and, where $b \le 1$ and $v$ is an odd multiple of
$2^{-8}$, $\rho_i < 2^{-8}$. Then $v = 1$ on subinterval 75 only, and
$r = zv - 1$ satisfies $|r| \le \rho_i$ with $\rho = \max_i \rho_i \le 2^{-7.472}$.

Where $z \ge 1$, $z$ is a multiple of $2^{-52}$, so $r$ is a multiple of
$2^{-60}$ below $2^{-7}$. Where $z < 1$, $z$ is a multiple of $2^{-53}$, so $r$
is a multiple of $2^{-60}$ below $2^{-7}$ for $v$ a multiple of $2^{-7}$, and a
multiple of $2^{-61}$ below $2^{-8}$ otherwise. In each case $r$ is a binary64
value. Also $\operatorname{RN}(zv)$ lies within a factor 2 of 1, so
$\operatorname{RN}(zv) - 1$ is exact (Sterbenz), and `exact_mul_add`
(`multiplier.md`) returns $r$ for both multipliers.

## Constants and polynomials

### Logarithms of $1/v$ and $\log_{b} 2$

For $b = e, 2, 10$, with $\lambda = \log_b(1/v)$, the tables hold $\lambda_h$,
the multiple of $2^{-42}$ nearest $\lambda$, and
$\lambda_l = \operatorname{RN}(\lambda - \lambda_h)$:
$|\lambda_h + \lambda_l - \lambda| \le 2^{-97.01}$, and both are zero where
$v = 1$. The constants $\kappa = \log_b 2$ split the same way into $K_h$, a
multiple of $2^{-42}$ ($K_h = 1$ for $b = 2$), and
$K_l = \operatorname{RN}(\kappa - K_h)$, with
$|\kappa - K_h - K_l| \le 2^{-101.4}$.

Since $|k| K_h < 2^{10}$ ($2^{11}$ for $b = 2$) and $|\lambda_h| < 1/2$, the
word $w = k K_h + \lambda_h$ is a multiple of $2^{-42}$ below $2^{11}$: one
fused operation (or, under `Dekker`, an exact product and an exact sum) forms
it exactly. For $b = 2, 10$, $I_h + I_l$ is the double word of $I = 1/\ln b$,
within $2^{-109.5}$. Thus, exactly,

$$
\log_b x = k\kappa + \lambda + I \ln(1 + r).
$$

### Polynomials

With $Q(r) = (\ln(1 + r) - r)/r^2$, `log.py` bounds $|p_b(r) - IQ(r)|$ over
$|r| \le \rho$:

| Base $b$ | Degree-6 binary64 error | Degree-3 binary32 error |
|---|---|---|
| $e$ | $\le 2^{-60.63}$ | $\le 2^{-35.10}$ |
| $2$ | $\le 2^{-56.31}$ | $\le 2^{-34.57}$ |
| $10$ | $\le 2^{-57.27}$ | $\le 2^{-36.30}$ |

The binary64 polynomials are written $p_b(r) = c_0 + rB(r)$, with $c_0 = -1/2$
for $b = e$.

## Evaluation forms

- `evaluate` and `evaluate_sum` form $(H, T)$ with $|T| \le |H|$
  for `ln`, `log2`, `log10`, `ln_1p`, and `log` (`log.md`).
- `ln_1p_pair` evaluates $\ln(1 + t + t_{l})$ for nonnegative double words
  $t + t_{l}$: for $t > 2^{-20}$, ordering $\max(t, 1)$ and $\min(t, 1)$ gives
  an exact `Fast2Sum` $1 + t = s + g$ feeding `evaluate_sum` with $g + t_{l}$;
  for $t \le 2^{-20}$, the cubic $t + (t_{l} - t^{2}(1/2 - t/3))$ omits at most
  $t^{4}/4 \le 2^{-82} \le 2^{-62}t$.
- `extended` and `extended_sum` form the renormalized natural logarithm
  $(H, T)$ with $H = \operatorname{RN}(H + T)$ by subtracting $r^2/2$ without
  error before adding the degree-9 polynomial `LOG_EXTENDED` (`pow.md`).
- `new32`, `evaluate32`, and `ln_1p32` form the single binary64 approximation
  narrowed by the binary32 kernels (`log.md`). `new32` computes $zv - 1$ via
  `M::mul_add` rather than `exact_mul_add`: for any operand with at most 44 significand bits (every widened binary32 operand, and
  $1 + x$ in `ln_1p32` for $|x| < 2^{43}$), $zv$ fits in 53 bits and $r$ is
  exact under both multipliers; on subinterval 75 ($v = 1$), $z - 1$ is exact
  for all binary64 operands; for general binary64 operands under `Dekker` on
  other subintervals, $|\hat r - r| \le (1 + \rho)u$, adding at most
  $(1 + \rho)u/(1 - \rho)$ to $|\ln(1 + r)|$ (`log.py` `e_general`).
