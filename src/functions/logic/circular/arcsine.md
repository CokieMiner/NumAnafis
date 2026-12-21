# Inverse sine

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. `arcsine.py` certifies both tables and
every error sum below.

| Function | binary64 | binary32 |
|---|---|---|
| `asin`, `acos`, `acsc`, `asec` | $\le 0.5 + 2^{-10}$ ULP | $\le 0.5 + 2^{-29}$ ULP |

## Special values

NaN gives NaN. `asin` and `acos` give NaN for $|x| > 1$ (including
$\pm\infty$), `acsc` and `asec` for $|x| < 1$. At $x = \pm 1$, `asin` and `acsc`
give $\pm\operatorname{RN}(\pi/2)$, `acos` and `asec` give $+0$ and
$\operatorname{RN}(\pi)$. `asin` keeps $\pm 0$; at $\pm\infty$, `acsc` gives
$\pm 0$ and `asec` gives $\operatorname{RN}(\pi/2)$. `asin` and `acsc` are odd.

## Reduction

Every finite in-domain operand reduces either directly to $\arcsin z$ (or
$\pi/2 - \operatorname{sign}(x)\arcsin z$) with $z \in [0, 31/32)$, or to the
half-angle identity $\arccos w = 2\arcsin y$ with $y = \sqrt{(1 - w)/2} < 0.13$:

| Regime | `asin`, `acsc` | `acos`, `asec` ($x > 0$) | `acos`, `asec` ($x < 0$) |
|---|---|---|---|
| Direct ($w < 31/32$) | $\pm\arcsin w$ | $\pi/2 - \arcsin w$ | $\pi/2 + \arcsin w$ |
| Half angle ($w \ge 31/32$) | $\pm(\pi/2 - 2\arcsin y)$ | $2\arcsin y$ | $\pi - 2\arcsin y$ |

Here $w = |x|$ for `asin` and `acos`, and $w = 1/|x|$ for `acsc` and `asec`.
Because $512/529 < 31/32$, `acsc` and `asec` split at $2$ and $529/512$
before dividing.

### Double-word reduced arguments

- **Reciprocal ($529/512 \le |x| < 2^{500}$).** $z = \operatorname{RN}(1/|x|)$
  and $z_l = \operatorname{RN}((1 - z|x|)\thinspace z)$ (`exact_mul_add`)
  satisfy $|z_l| \le 0.51 u z$ and $|z + z_l - 1/|x|| \le 1.01 u^2 z$.
- **Half angle ($31/32 \le |x| < 1$).** $u = (1 - |x|)/2 \in (0, 1/64]$ is
  exact by Sterbenz's lemma; $y = \operatorname{RN}(\sqrt{u})$ and
  $y_l = \operatorname{RN}((u - y^2)\thinspace\operatorname{RN}(0.5/y))$
  satisfy $|y_l| \le 1.001 u y$ and $|y + y_l - \sqrt{u}| \le 1.5 u^2 y$.
- **Half-angle quotient ($1 < |x| < 529/512$).** $D = 2|x|$ and $d = |x| - 1$
  are exact; $v = \operatorname{RN}(1/D)$ gives $u = \operatorname{RN}(dv)$ and
  $u_l = \operatorname{RN}((d - u D)\thinspace v)$ with $|u_l| \le 0.51 u\thinspace u$
  and $|u + u_l - d/D| \le 1.01 u^2 u$. Setting $y = \operatorname{RN}(\sqrt{u})$
  and $y_l = \operatorname{RN}(((u - y^2) + u_l)\thinspace\operatorname{RN}(0.5/y))$
  gives $|y_l| \le 1.255 u y$ and $|y + y_l - \sqrt{d/D}| \le 5.09 u^2 y$.

## Split-regime Chebyshev tables

The direct range $[0, 31/32)$ splits at $1/2$ into two Chebyshev tables storing
double words $(a_{0,h}, a_{0,l}) \approx \arcsin c$ and
$(b_{1,h}, b_{1,l}) \approx (1 - c^2)^{-1/2}$ followed by single-word
coefficients $b_2, \dots, b_d$:

$$
\arcsin(c + h) \approx a_0 + b_1 h + b_2 h^2 + \dots + b_d h^d .
$$

### Low table (`ARCSINE_LOW`, $z \in [0, 1/2]$)

Rounding $128 z$ via `SHIFT` ($3 \cdot 2^{51}$) selects row
$k \in \lbrace 0, \dots, 64\rbrace$ with center $c_k = k/128$ and exact step
$h = z - c_k$ ($|h| \le 1/256$; $[0, 1/256]$ on row 0 and $[-1/256, 0]$ on
row 64). Each row holds a degree-7 Chebyshev polynomial ($d = 7$). Row 0 pins
$a_0 = 0$, $b_1 = 1$, and $b_2 = b_4 = b_6 = 0$, fitting
$(\arcsin h / h - 1)/h^2$ on $h^2 \in [0, 2^{-16}]$ so relative accuracy holds
as $z \to 0$.

### High table (`ARCSINE_HIGH`, $z \in [1/2, 31/32)$)

For $1 - z \in (2^{-5}, 2^{-1}]$, shifting `(1 - z).to_bits() - 1` by 47 bits
and subtracting `UPPER_BASE` ($0\text{x}7\text{f}40$) selects one of 128 rows
(32 per binade of $1 - z$): binade index $b \in \lbrace 0, 1, 2, 3\rbrace$ and
subinterval $j \in \lbrace 0, \dots, 31\rbrace$, with center
$c = 1 - 2^{b - 5}(1 + (2j + 1)/64)$ and exact step $h = (1 - c) - (1 - z)$,
$|h| \le 2^{b - 11}$. Each row holds a degree-8 Chebyshev polynomial ($d = 8$).

Using `arb_poly` Taylor shifts over 4 subintervals per row against 45-term
exact Taylor expansions plus geometric tails, `arcsine.py` certifies:

$$
\max_{\text{low}} \frac{|Q(c + h) - \arcsin(c + h)|}{\min(\arcsin, \arccos)} \le 2^{-64.80},
\qquad
\max_{\text{high}} \frac{|Q(c + h) - \arcsin(c + h)|}{\min(\arcsin, \arccos)} \le 2^{-64.36} .
$$

## Binary64

Each row forms $(p, p_e)$ via `two_product` of $(b_{1,h}, h)$ and evaluates
$s = b_{1,l} + b_2 h + \dots + b_d h^{d - 1}$ in 3-level Estrin form ($d = 7$
on `ARCSINE_LOW`, $d = 8$ on `ARCSINE_HIGH`). On `acsc`, `asec`, and
half-angle paths, $z_l(b_{1,h} + 2 b_2 h + 3 b_3 h^2)$ adds the first-order
residual to $p_e$.

- **`asin`, `acsc` (direct).** Since $a_{0,h} = 0$ on row 0 and
  $|p| < 0.0046 < 0.0078 \le a_{0,h}$ on every row $k \ge 1$ (and
  $|p| < 0.0059 < 0.528 \le a_{0,h}$ on `ARCSINE_HIGH`),
  $(H, e) = \operatorname{Fast2Sum}(a_{0,h}, p)$ is exact; the kernel returns
  $\operatorname{RN}(H + (h s + (p_e + (a_{0,l} + e))))$ with the sign of $x$.
- **`acos`, `asec` (direct).** With $\sigma = \operatorname{sign}(x) \in \lbrace -1, +1\rbrace$,
  $|a_{0,h}| \le 1.32 < \pi_h/2$ makes
  $(A, e_A) = \operatorname{Fast2Sum}(\pi_h/2, -\sigma a_{0,h})$ exact and
  independent of Estrin, with $A_l = \pi_l/2 + (e_A - \sigma a_{0,l})$. Then
  $A \ge 0.25 > |p|$ makes $(H, e_p) = \operatorname{Fast2Sum}(A, -\sigma p)$
  exact, and the kernel returns
  $\operatorname{RN}(H + ((e_p + A_l) - \sigma(h s + p_e)))$.
- **Half angle (`asin`, `acos`, `acsc`, `asec`).** `eval_wide` produces
  $(H, L) \approx \arcsin y$ on rows $0 \dots 16$ of `ARCSINE_LOW`, and
  `complete_half` forms $\pi/2 - 2(H + L)$, $2(H + L)$, or $\pi - 2(H + L)$
  by `Fast2Sum` (value at least $\pi/2 - 2\arcsin(0.13) > 1.31$ when
  subtracting from $\pi/2$ or $\pi$).

`arcsine.py` tracks every rounding under both multipliers across all 193 rows:

| Multiplier | `asin`, `acos` (direct) | `acsc`, `asec` (direct) | Half angle ($\vert x\vert \ge 31/32$) | Arc ($1 < \vert x\vert < 529/512$) |
|---|---|---|---|---|
| `Fma` | $\delta \le 0.00053u$ | $\delta \le 0.00054u$ | $\delta \le 0.00011u$ | $\delta \le 0.00011u$ |
| `Dekker` | $\delta \le 0.00059u$ | $\delta \le 0.00059u$ | $\delta \le 0.00014u$ | $\delta \le 0.00014u$ |

By the binade argument of `quotient.md`, every binary64 result lies within
$0.5 + 2^{53}\delta < 0.5 + 2^{-10}$ ULP.

**Limits.** On row 0 for tiny $|x| < 2^{-30}$, $h = |x|$ gives $h^2 < 2^{-60}$
and $\arcsin x = x$ exactly (subnormal inputs stay exact and $\pm 0$ keeps its
sign via `copysign`). For $|x| \ge 2^{500}$, $\arcsin(1/x) = 1/x$ and
$\arccos(1/x) = \pi/2 - 1/x$ within $2^{-1000}$, so `acsc` returns
$\operatorname{RN}(1/x)$ and `asec` returns $\operatorname{RN}(\pi/2)$.

## Binary32

The binary32 kernel widens the operand to binary64 and evaluates the same
tables without `two_product` (`NARROW = true`). The widening is deliberate:
`ARCSINE_LOW` and `ARCSINE_HIGH` are binary64 rows, so a binary32 kernel would
need its own tables and certificate, and the binary64 evaluation already meets
the binary32 bound ($0.5 + 2^{-29}$ on the direct paths). For $z < 1/32$, a 5-term odd
Taylor polynomial
$$
z + z^3\left(\frac{1}{6} + \frac{3}{40} z^2 + \frac{5}{112} z^4 + \frac{35}{1152} z^6 + \frac{63}{2816} z^8\right)
$$
has relative truncation error at most $2^{-65.8}$, keeping $|h|/z \le 1/8$ on
every row of `ARCSINE_LOW` reached by the single-word path (rows $4 \dots 64$).

For `asin` and `acsc`, the single-word sum
$a_{0,h} + (b_{1,h} h + (h^2 r + a_{0,l} + b_{1,h} z_l))$ drops $b_{1,l}$ and
needs no `Fast2Sum`. For `acos` and `asec`, the parallel anchor
$(A, A_l) = \operatorname{Fast2Sum}(\pi_h/2, -\sigma a_{0,h}) + (0, \pi_l/2 - \sigma a_{0,l})$
yields $A + (A_l - \sigma(b_{1,h} h + h^2 r + b_{1,h} z_l))$.

`arcsine.py` bounds the pre-final-addition relative error across all four
paths and both multipliers by $\delta \le 0.148u$ (`Fma`) and $\delta \le 0.255u$
(`Dekker`). The rounded binary64 value lies within $(0.5 + 0.255) < 1$
binary64 ULP of the exact value, and narrowing once to binary32 gives at most
$0.5 + 2^{-29}$ binary32 ULP, subnormal results included (`product.md`).
