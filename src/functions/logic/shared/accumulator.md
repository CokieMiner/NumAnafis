# Exact super-accumulator (`Accumulator`)

`Accumulator` holds exact signed sums of products of finite binary64 values
over the full binary64 exponent range.

| Operation | Hypotheses | Guarantee |
|---|---|---|
| `add(x, y, k)` | finite binary64 $x, y$, $0 \le k \le 2$, fewer than $2^{20}$ terms | exact sum $S = N\cdot 2^{-2148}$ |
| `exponent()` | exact accumulated sum $S$ | $e$ with $2^e \le \vert S\vert < 2^{e + 1}$, or `None` for zero |
| `pair(n)` | $2^n\vert S\vert$ below overflow threshold | $h = \operatorname{RN}(2^n S)$ correctly rounded; $\vert h + l - 2^n S\vert \le 2^{-120}\vert 2^n S\vert$ when $h$ is normal |

## Exact representation and accumulation

An `Accumulator` holds an integer $N$ in two's complement over 66 words
(4224 bits) standing for $S = N \cdot 2^{-2148}$. Every finite binary64 value
is $\pm F \cdot 2^e$ with $F < 2^{53}$ and $e \ge -1074$ (`Scaled::decode` in
`scaled.md`, which normalizes subnormal significands; the product shifts back
by exactly the trailing zeros that normalization added).

The product of two finite binary64 values is an integer $F_x F_y < 2^{106}$
times $2^{e_x + e_y}$ with $e_x + e_y \ge -2148$, so every product is an
exact integer multiple of $2^{-2148}$ below $2^{2048}$. `add` multiplies by
$2^k$ ($0 \le k \le 2$), splits the aligned 106-bit product across three
64-bit words, and propagates carries (or borrows) upward until zero. Two's
complement arithmetic modulo $2^{4224}$ stays exact while $|N| < 2^{4223}$;
fewer than $2^{20}$ terms below $2^{2050}$ stay below
$2^{2070}\cdot 2^{2148} = 2^{4218}$.

## Leading exponent and double-word extraction

- `exponent` locates the lowest nonzero word when $N < 0$ so each word of
  $|N|$ is read on the fly without copying `words` (trailing zeros stay $0$,
  the lowest nonzero word negates, and higher words invert), returning the top
  bit position $t$ of $|N|$ plus $-2148$, so
  $2^{t - 2148} \le |S| < 2^{t - 2147}$.
- `pair(n)` extracts the top 124 bits of $|N|$ as an integer
  $M \in [2^{123}, 2^{124})$ (or all of $|N|$ when shorter) on the grid
  $g = b - 2148 + n$ for the position $b$ of the last kept bit, with the sticky
  flag set iff any lower bit is nonzero. That meets output invariant (O) of
  `scaled.md`, so `Scaled::round` produces $h = \operatorname{RN}(2^n S)$
  correctly, including subnormals and zero.
- For finite nonzero $h$, decoding $h$ onto the same grid $g$ gives an exact
  integer $H$ (shifting left, or right over zero trailing bits when $h$ has
  fewer bits than the window), and `Scaled::round` on $(M - H)2^g$ gives $l$.
  Since the dropped sticky fraction moves the remainder by less than $2^g$ and
  $|(M + \delta)2^g| \ge 2^{g + 123}$, $h + l$ lies within $2^g$ plus half an
  ulp of $l$ — below $2^{-120}|2^n S|$ relative when $h$ is normal.
