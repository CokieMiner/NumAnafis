# Time per call

Median time per call, in nanoseconds, of every function with a native kernel,
beside the `std` function of the same name where `std` has one.
[BOUNDS.md](BOUNDS.md) lists the proved error bound of each kernel.

The figures come from `cargo bench -p num_anafis_bench --bench functions` and
`--bench comparisons` (`bench/`). Each benchmark makes one scalar call per
operand, the operand taken through `black_box`, over 1024 operands of the
listed domain; a figure is the least of the medians of three runs of 1000
samples. Complex operands have both components in $\pm[2^{-10}, 2^6)$, divided
by 4 for the operand of `exp10` and the exponent of `pow`.

- Machine: AMD Ryzen AI 7 350 (Zen 5), one core (`taskset -c 2`), `performance`
  platform profile; Linux with glibc 2.44, which the `std` columns call;
  rustc 1.102.0-nightly, default x86-64 target, where the kernels select their
  FMA instantiation at run time.
- The portable columns are the `no_std` build (`--no-default-features`): the
  SSE2 `sqrt` of `core::arch`, the integer `fma` and rounding kernels, and the
  `Dekker` multiplier.
- `std` has no `exp10`; its column is `powf` with base 10. A dash marks a
  function without a `std` counterpart.
- The textbook column is the usual formula from the platform functions
  (Smith's quotient, Kahan's square root, the polar cube root, Hull, Fairgrieve,
  and Tang's arcsine), without componentwise bounds or the Annex G special
  values.

Times move by a few percent between runs and with code layout. The same
1024 operands repeat in every sample, so the branch predictor learns the
data-dependent branches of a kernel; on fresh operands such a kernel is
slower than listed.

## Real functions

| Function | Operands | `f32` | `f32` std | `f64` | `f64` std | portable `f32` | portable `f64` |
|---|---|---|---|---|---|---|---|
| `mul_add` | $\pm[2^{-10}, 2^6)$ | 1.34 | 1.86 | 1.85 | 1.86 | 1.33 | 2.96 |
| `sqrt` | $[2^{-10}, 2^6)$ | 0.92 | 0.91 | 1.54 | 1.53 | 0.90 | 1.52 |
| `rsqrt` | $[2^{-10}, 2^6)$ | 1.42 | - | 2.32 | - | 1.42 | 2.32 |
| `recip` | $\pm[2^{-10}, 2^6)$ | 0.52 | - | 0.82 | - | 0.51 | 0.82 |
| `hypot` | $\pm[2^{-10}, 2^6)$ | 1.53 | 1.54 | 2.43 | 3.94 | 1.53 | 5.38 |
| `cbrt` | $\pm[2^{-10}, 2^6)$ | 2.15 | 2.99 | 3.11 | 8.91 | 2.51 | 7.25 |
| `sin` | $\pm[2^{-10}, 2^6)$ | 1.90 | 1.35 | 3.43 | 6.31 | 2.72 | 6.33 |
| `cos` | $\pm[2^{-10}, 2^6)$ | 1.90 | 1.41 | 3.52 | 6.57 | 2.71 | 6.30 |
| `sin_cos` | $\pm[2^{-10}, 2^6)$ | 2.37 | 1.78 | 4.76 | 7.41 | 3.29 | 8.79 |
| `tan` | $\pm[2^{-10}, 2^6)$ | 2.45 | 3.81 | 5.39 | 6.59 | 3.26 | 8.83 |
| `cot` | $\pm[2^{-10}, 2^6)$ | 2.46 | - | 5.05 | - | 3.27 | 11.0 |
| `sec` | $\pm[2^{-10}, 2^6)$ | 2.15 | - | 4.56 | - | 2.92 | 9.98 |
| `csc` | $\pm[2^{-10}, 2^6)$ | 2.12 | - | 4.53 | - | 2.93 | 10.0 |
| `sinc` | $\pm[2^{-10}, 2^6)$ | 2.10 | - | 4.36 | - | 2.93 | 9.54 |
| `sin_pi` | $\pm[2^{-10}, 2^6)$ | 2.01 | - | 3.33 | - | 2.45 | 6.59 |
| `cos_pi` | $\pm[2^{-10}, 2^6)$ | 1.76 | - | 3.15 | - | 2.36 | 6.02 |
| `atan` | $\pm[2^{-10}, 2^6)$ | 2.58 | 3.41 | 4.90 | 6.11 | 3.30 | 9.97 |
| `acot` | $\pm[2^{-10}, 2^6)$ | 2.58 | - | 4.91 | - | 3.29 | 9.97 |
| `atan2` | $\pm[2^{-10}, 2^6)$ | 3.03 | 6.36 | 5.21 | 8.64 | 4.06 | 10.5 |
| `asin` | $(-1, 1)$ | 2.65 | 3.54 | 2.93 | 2.87 | 3.60 | 5.50 |
| `acos` | $(-1, 1)$ | 3.12 | 3.84 | 3.55 | 2.70 | 4.38 | 6.11 |
| `acsc` | $\pm(1, 65)$ | 4.51 | - | 5.69 | - | 8.24 | 11.2 |
| `asec` | $\pm(1, 65)$ | 4.82 | - | 6.11 | - | 8.40 | 11.6 |
| `exp` | $\pm[2^{-10}, 2^6)$ | 1.26 | 1.65 | 1.45 | 2.24 | 1.88 | 2.39 |
| `exp2` | $\pm[2^{-10}, 2^6)$ | 1.24 | 1.64 | 1.37 | 1.68 | 1.61 | 1.77 |
| `exp10` | $\pm[2^{-12}, 2^4)$ | 1.33 | 2.62 | 1.67 | 6.42 | 1.93 | 2.47 |
| `exp_m1` | $\pm[2^{-10}, 2^6)$ | 1.38 | 2.12 | 3.46 | 3.12 | 2.12 | 6.20 |
| `sinh` | $\pm[2^{-10}, 2^6)$ | 2.16 | 2.15 | 3.89 | 3.40 | 3.10 | 7.00 |
| `cosh` | $\pm[2^{-10}, 2^6)$ | 1.98 | 2.12 | 3.83 | 3.42 | 2.75 | 6.79 |
| `sinh_cosh` | $\pm[2^{-10}, 2^6)$ | 2.51 | - | 5.26 | - | 3.82 | 10.3 |
| `tanh` | $\pm[2^{-10}, 2^6)$ | 2.62 | 2.64 | 6.18 | 5.00 | 3.81 | 11.6 |
| `coth` | $\pm[2^{-10}, 2^6)$ | 2.63 | - | 6.17 | - | 3.82 | 11.6 |
| `sech` | $\pm[2^{-10}, 2^6)$ | 2.13 | - | 4.83 | - | 3.01 | 10.5 |
| `csch` | $\pm[2^{-10}, 2^6)$ | 2.46 | - | 5.21 | - | 3.30 | 10.7 |
| `asinh` | $\pm[2^{-10}, 2^6)$ | 2.03 | 2.81 | 2.58 | 7.07 | 2.53 | 4.41 |
| `acosh` | $(1, 65)$ | 2.60 | 2.70 | 4.55 | 8.73 | 3.68 | 9.80 |
| `acsch` | $\pm[2^{-10}, 2^6)$ | 2.74 | - | 3.86 | - | 3.58 | 7.73 |
| `asech` | $[0, 1)$ | 2.92 | - | 7.17 | - | 4.01 | 15.2 |
| `atanh` | $(-1, 1)$ | 3.19 | 3.81 | 3.59 | 5.21 | 4.44 | 6.26 |
| `acoth` | $\pm(1, 65)$ | 4.36 | - | 4.74 | - | 8.23 | 9.64 |
| `ln` | $[2^{-10}, 2^6)$ | 1.58 | 1.65 | 2.35 | 2.12 | 2.13 | 5.65 |
| `log2` | $[2^{-10}, 2^6)$ | 1.54 | 1.65 | 2.61 | 2.32 | 2.18 | 7.32 |
| `log10` | $[2^{-10}, 2^6)$ | 1.56 | 2.13 | 2.79 | 4.83 | 2.26 | 7.32 |
| `ln_1p` | $\pm[2^{-16}, 1)$ | 1.51 | 2.08 | 2.41 | 2.68 | 1.90 | 4.28 |
| `log` | $x, b \in [2^{-10}, 2^6)$ | 3.02 | 3.18 | 5.48 | 4.70 | 3.47 | 14.1 |
| `pow` | $x \in [2^{-10}, 2^6)$, $y \in \pm[2^{-12}, 2^4)$ | 4.40 | 3.13 | 6.76 | 7.12 | 6.50 | 14.5 |
| `erf` | $\pm[2^{-10}, 2^6)$ | 1.60 | - | 2.55 | - | 1.81 | 4.75 |
| `erfc` | $\pm[2^{-10}, 2^6)$ | 1.90 | - | 3.19 | - | 4.41 | 5.77 |
| `erfcx` | $\pm[2^{-10}, 2^6)$ | 2.28 | - | 3.23 | - | 2.74 | 5.62 |
| `erfi` | $\pm[2^{-10}, 2^6)$ | 1.99 | - | 3.75 | - | 2.59 | 7.30 |
| `dawson` | $\pm[2^{-10}, 2^6)$ | 1.91 | - | 2.88 | - | 2.41 | 5.37 |
| `gamma` | $\pm[2^{-10}, 2^6)$ | 4.41 | - | 9.35 | - | 7.19 | 19.0 |
| `lgamma` | $\pm[2^{-10}, 2^6)$ | 5.05 | - | 9.22 | - | 9.27 | 19.7 |
| `digamma` | $\pm[2^{-10}, 2^6)$ | 5.51 | - | 9.81 | - | 8.47 | 17.5 |
| `trigamma` | $\pm[2^{-10}, 2^6)$ | 2.98 | - | 5.84 | - | 3.69 | 11.7 |
| `tetragamma` | $\pm[2^{-10}, 2^6)$ | 3.55 | - | 7.12 | - | 4.40 | 14.0 |
| `beta` | $\pm[2^{-10}, 2^6)$ | 17.1 | - | 44.4 | - | 30.8 | 87.6 |
| `zeta` | $\pm[2^{-10}, 2^6)$ | 2.15 | - | 3.30 | - | 2.72 | 6.82 |
| `elliptic_k` | $(-1, 1)$ | 2.38 | - | 3.01 | - | 2.77 | 5.70 |
| `elliptic_e` | $(-1, 1)$ | 2.38 | - | 3.02 | - | 2.75 | 5.59 |
| `lambert_w` | $x \in [2^{-10}, 2^6)$, $k = 0$ | 3.39 | - | 5.11 | - | 3.51 | 8.64 |
| `hermite` | $x \in \pm[2^{-10}, 2^6)$, $n \in \lbrace 3, \dots, 34\rbrace$ | 51.8 | - | 85.5 | - | 73.3 | 161 |
| `assoc_legendre` | $x \in (-1, 1)$, $n \in \lbrace 3, \dots, 34\rbrace$, $m \in \lbrace 0, 1, 2, 3\rbrace$ | 127 | - | 130 | - | 173 | 175 |
| `floor` | $\pm[2^{-10}, 2^6)$ | 0.68 | 1.08 | 0.81 | 1.10 | 0.81 | 0.67 |
| `ceil` | $\pm[2^{-10}, 2^6)$ | 0.70 | 1.05 | 0.69 | 1.03 | 0.70 | 0.69 |
| `round` | $\pm[2^{-10}, 2^6)$ | 0.95 | 1.23 | 0.94 | 1.23 | 0.95 | 0.94 |
| `trunc` | $\pm[2^{-10}, 2^6)$ | 0.63 | 1.00 | 0.64 | 1.23 | 0.63 | 0.63 |
| `fract` | $\pm[2^{-10}, 2^6)$ | 0.71 | 1.43 | 0.70 | 1.43 | 0.71 | 0.70 |
| `abs` | $\pm[2^{-10}, 2^6)$ | 0.29 | 0.29 | 0.28 | 0.28 | 0.28 | 0.28 |
| `signum` | $\pm[2^{-10}, 2^6)$ | 0.48 | 0.47 | 0.48 | 0.47 | 0.48 | 0.48 |

## Complex functions

| Operation | `Complex<f32>` | `Complex<f64>` | portable `Complex<f64>` | textbook `Complex<f64>` |
|---|---|---|---|---|
| `*` | 1.17 | 2.38 | 6.92 | 0.64 |
| `/` | 1.47 | 4.50 | 10.4 | 1.72 |
| `recip` | 1.64 | 2.99 | 7.70 | 0.83 |
| `mul_add` | 3.64 | 4.81 | 8.11 | 6.94 |
| `abs` | 1.52 | 2.42 | 5.37 | - |
| `signum` | 2.36 | 4.50 | 12.1 | - |
| `hypot` | 5.47 | 14.5 | 29.7 | - |
| `sqrt` | 4.10 | 7.46 | 15.2 | 6.24 |
| `rsqrt` | 4.41 | 9.25 | 18.2 | - |
| `cbrt` | 6.96 | 14.2 | 21.7 | 35.0 |
| `exp` | 3.39 | 7.14 | 12.6 | 9.48 |
| `exp2` | 3.55 | 9.11 | 20.2 | - |
| `exp10` | 3.60 | 9.25 | 20.2 | - |
| `exp_m1` | 4.35 | 12.3 | 22.7 | - |
| `ln` | 5.07 | 9.17 | 19.0 | - |
| `log2` | 5.32 | 10.4 | 23.2 | - |
| `log10` | 5.39 | 11.0 | 23.4 | - |
| `ln_1p` | 5.69 | 11.9 | 22.8 | - |
| `log` | 11.9 | 33.3 | 62.6 | - |
| `pow` | 15.7 | 30.2 | 54.6 | - |
| `sinh` | 4.50 | 9.96 | 20.5 | - |
| `cosh` | 4.39 | 9.79 | 19.9 | - |
| `sin` | 4.84 | 10.1 | 20.3 | - |
| `cos` | 4.51 | 9.87 | 20.3 | - |
| `sin_pi` | 5.38 | 10.2 | 22.0 | - |
| `cos_pi` | 5.29 | 10.2 | 21.7 | - |
| `tanh` | 5.95 | 14.6 | 31.2 | - |
| `coth` | 5.95 | 14.2 | 30.7 | - |
| `sech` | 5.32 | 14.2 | 31.3 | - |
| `csch` | 5.92 | 14.2 | 30.3 | - |
| `tan` | 6.27 | 14.9 | 31.4 | - |
| `cot` | 6.21 | 14.5 | 30.8 | - |
| `sec` | 5.36 | 14.2 | 31.2 | - |
| `csc` | 6.28 | 14.4 | 30.6 | - |
| `sinc` | 5.68 | 14.8 | 30.0 | - |
| `atanh` | 6.91 | 13.5 | 25.0 | 11.7 |
| `acoth` | 6.86 | 13.5 | 24.7 | - |
| `atan` | 7.25 | 13.5 | 25.0 | - |
| `acot` | 7.33 | 13.8 | 24.8 | - |
| `atan2` | 10.9 | 28.0 | 39.8 | - |
| `asin` | 11.9 | 32.0 | 45.6 | 18.3 |
| `acos` | 11.9 | 31.8 | 46.9 | - |
| `asinh` | 12.6 | 32.2 | 46.1 | - |
| `acosh` | 11.9 | 31.8 | 46.2 | - |
| `acsc` | 12.8 | 34.5 | 50.8 | - |
| `asec` | 12.4 | 34.3 | 50.9 | - |
| `acsch` | 13.0 | 34.6 | 50.9 | - |
| `asech` | 12.5 | 33.9 | 50.7 | - |
| `erf` | 29.5 | 37.5 | 61.9 | - |
| `erfc` | 29.1 | 37.1 | 59.8 | - |
| `erfcx` | 20.5 | 29.9 | 46.3 | - |
| `erfi` | 30.1 | 37.9 | 60.9 | - |
| `dawson` | 16.0 | 24.5 | 39.7 | - |
| `faddeeva` | 20.6 | 29.5 | 46.2 | - |
| `gamma` | 31.2 | 113 | 192 | - |
| `lgamma` | 24.0 | 96.2 | 167 | - |
| `digamma` | 19.0 | 79.9 | 165 | - |
| `trigamma` | 17.1 | 88.8 | 194 | - |
| `tetragamma` | 19.8 | 97.8 | 183 | - |
| `beta` | 73.7 | 292 | 493 | - |
| `zeta` | 23.7 | 65.3 | 115 | - |
| `floor` | 1.25 | 1.22 | 1.22 | - |
| `ceil` | 1.27 | 1.26 | 1.25 | - |
| `round` | 2.01 | 1.71 | 1.69 | - |
| `trunc` | 1.32 | 1.11 | 1.10 | - |
| `fract` | 1.26 | 1.23 | 1.23 | - |

| Exact path of complex `mul_add` | `Complex<f64>` |
|---|---|
| addend cancelling the rounded product | 20.1 |
| factors scaled by $2^{450}$ and $2^{-450}$ | 4.76 |

## Polygamma

Orders $n \in \lbrace 3, \dots, 34 \rbrace$; the real operand and each
component of the complex operand are in $\pm[2^{-10}, 2^6)$.

| Format | Default | Portable |
|---|---:|---:|
| `f32` | 58.1 | 93.5 |
| `f64` | 112 | 229 |
| `Complex<f32>` | 267 | 415 |
| `Complex<f64>` | 609 | 1029 |

## Zeta derivatives

Orders $n \in \lbrace 3, \dots, 34 \rbrace$; the real operand and each
component of the complex operand are in $\pm[2^{-10}, 2^6)$.

| Format | Default | Portable |
|---|---:|---:|
| `f32` | 1362 | 2327 |
| `f64` | 2009 | 3746 |
| `Complex<f32>` | 13960 | 20080 |
| `Complex<f64>` | 48450 | 72820 |
