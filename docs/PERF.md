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
- The portable columns are the default baseline x86-64 `no_std` build
  (`--no-default-features`, without compile-time `+fma`): the SSE2 `sqrt` of
  `core::arch`, Boldo–Melquiond software `fma`, portable rounding, and the
  `Dekker` multiplier. `no_std` builds on targets with compile-time hardware
  FMA (e.g., `-C target-cpu=x86-64-v3` or `AArch64`) use hardware FMA directly.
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
| `mul_add` | $\pm[2^{-10}, 2^6)$ | 1.03 | 1.85 | 1.04 | 1.85 | 1.32 | 2.93 |
| `sqrt` | $[2^{-10}, 2^6)$ | 0.91 | 0.91 | 1.53 | 1.53 | 0.90 | 1.51 |
| `rsqrt` | $[2^{-10}, 2^6)$ | 1.43 | - | 2.33 | - | 1.41 | 2.30 |
| `recip` | $\pm[2^{-10}, 2^6)$ | 0.51 | - | 0.82 | - | 0.51 | 0.81 |
| `hypot` | $\pm[2^{-10}, 2^6)$ | 1.52 | 1.54 | 2.37 | 3.97 | 1.52 | 6.19 |
| `cbrt` | $\pm[2^{-10}, 2^6)$ | 2.15 | 2.97 | 3.05 | 8.91 | 2.51 | 7.20 |
| `sin` | $\pm[2^{-10}, 2^6)$ | 1.89 | 1.35 | 3.41 | 6.28 | 2.70 | 6.28 |
| `cos` | $\pm[2^{-10}, 2^6)$ | 1.90 | 1.41 | 3.52 | 6.55 | 2.71 | 6.29 |
| `sin_cos` | $\pm[2^{-10}, 2^6)$ | 2.31 | 1.76 | 4.75 | 7.38 | 3.30 | 8.70 |
| `tan` | $\pm[2^{-10}, 2^6)$ | 2.44 | 3.79 | 4.44 | 6.56 | 3.24 | 8.75 |
| `cot` | $\pm[2^{-10}, 2^6)$ | 2.46 | - | 5.03 | - | 3.23 | 10.9 |
| `sec` | $\pm[2^{-10}, 2^6)$ | 2.14 | - | 4.53 | - | 2.91 | 9.93 |
| `csc` | $\pm[2^{-10}, 2^6)$ | 2.15 | - | 4.52 | - | 2.92 | 9.97 |
| `sinc` | $\pm[2^{-10}, 2^6)$ | 2.10 | - | 4.34 | - | 2.91 | 9.43 |
| `sin_pi` | $\pm[2^{-10}, 2^6)$ | 2.00 | - | 3.31 | - | 2.42 | 6.53 |
| `cos_pi` | $\pm[2^{-10}, 2^6)$ | 1.76 | - | 3.13 | - | 2.34 | 5.96 |
| `atan` | $\pm[2^{-10}, 2^6)$ | 2.57 | 3.39 | 4.88 | 6.08 | 3.27 | 9.87 |
| `acot` | $\pm[2^{-10}, 2^6)$ | 2.58 | - | 4.89 | - | 3.27 | 9.86 |
| `atan2` | $\pm[2^{-10}, 2^6)$ | 3.02 | 6.35 | 5.18 | 8.60 | 4.03 | 10.3 |
| `asin` | $(-1, 1)$ | 2.64 | 3.51 | 2.92 | 2.86 | 3.56 | 5.45 |
| `acos` | $(-1, 1)$ | 3.10 | 3.79 | 3.51 | 2.75 | 4.33 | 6.07 |
| `acsc` | $\pm(1, 65)$ | 4.49 | - | 5.67 | - | 8.19 | 11.2 |
| `asec` | $\pm(1, 65)$ | 4.79 | - | 6.08 | - | 8.33 | 11.5 |
| `exp` | $\pm[2^{-10}, 2^6)$ | 1.29 | 1.64 | 1.45 | 2.25 | 1.87 | 2.37 |
| `exp2` | $\pm[2^{-10}, 2^6)$ | 1.24 | 1.64 | 1.36 | 1.69 | 1.58 | 1.76 |
| `exp10` | $\pm[2^{-12}, 2^4)$ | 1.30 | 2.62 | 1.67 | 6.38 | 1.91 | 2.46 |
| `exp_m1` | $\pm[2^{-10}, 2^6)$ | 1.37 | 2.12 | 3.45 | 3.19 | 2.12 | 6.18 |
| `sinh` | $\pm[2^{-10}, 2^6)$ | 2.16 | 2.16 | 3.85 | 3.39 | 3.08 | 6.95 |
| `cosh` | $\pm[2^{-10}, 2^6)$ | 1.98 | 2.13 | 3.81 | 3.41 | 2.72 | 6.75 |
| `sinh_cosh` | $\pm[2^{-10}, 2^6)$ | 2.50 | - | 5.24 | - | 3.79 | 10.2 |
| `tanh` | $\pm[2^{-10}, 2^6)$ | 2.62 | 2.63 | 6.15 | 4.99 | 3.78 | 11.5 |
| `coth` | $\pm[2^{-10}, 2^6)$ | 2.62 | - | 6.22 | - | 3.79 | 11.5 |
| `sech` | $\pm[2^{-10}, 2^6)$ | 2.12 | - | 4.80 | - | 2.98 | 10.4 |
| `csch` | $\pm[2^{-10}, 2^6)$ | 2.45 | - | 5.21 | - | 3.28 | 10.6 |
| `asinh` | $\pm[2^{-10}, 2^6)$ | 2.03 | 2.80 | 2.57 | 7.14 | 2.51 | 4.37 |
| `acosh` | $(1, 65)$ | 2.53 | 2.69 | 4.53 | 8.20 | 3.65 | 9.73 |
| `acsch` | $\pm[2^{-10}, 2^6)$ | 2.74 | - | 3.85 | - | 3.55 | 7.68 |
| `asech` | $[0, 1)$ | 2.90 | - | 7.15 | - | 4.00 | 15.0 |
| `atanh` | $(-1, 1)$ | 3.17 | 3.80 | 3.56 | 5.18 | 4.45 | 6.18 |
| `acoth` | $\pm(1, 65)$ | 4.35 | - | 4.73 | - | 8.16 | 9.57 |
| `ln` | $[2^{-10}, 2^6)$ | 1.57 | 1.64 | 2.37 | 2.13 | 2.12 | 5.62 |
| `log2` | $[2^{-10}, 2^6)$ | 1.53 | 1.64 | 2.60 | 2.30 | 2.17 | 7.27 |
| `log10` | $[2^{-10}, 2^6)$ | 1.54 | 2.11 | 2.77 | 4.89 | 2.23 | 7.25 |
| `ln_1p` | $\pm[2^{-16}, 1)$ | 1.52 | 2.08 | 2.41 | 2.66 | 1.88 | 4.25 |
| `log` | $x, b \in [2^{-10}, 2^6)$ | 3.02 | 3.17 | 5.46 | 4.74 | 3.44 | 14.0 |
| `pow` | $x \in [2^{-10}, 2^6)$, $y \in \pm[2^{-12}, 2^4)$ | 4.37 | 3.11 | 6.71 | 7.05 | 6.46 | 14.4 |
| `erf` | $\pm[2^{-10}, 2^6)$ | 1.59 | - | 2.55 | - | 1.80 | 4.72 |
| `erfc` | $\pm[2^{-10}, 2^6)$ | 1.91 | - | 3.17 | - | 4.38 | 5.72 |
| `erfcx` | $\pm[2^{-10}, 2^6)$ | 2.32 | - | 3.22 | - | 2.71 | 5.57 |
| `erfi` | $\pm[2^{-10}, 2^6)$ | 1.99 | - | 3.74 | - | 2.57 | 7.24 |
| `dawson` | $\pm[2^{-10}, 2^6)$ | 1.90 | - | 2.88 | - | 2.41 | 5.34 |
| `gamma` | $\pm[2^{-10}, 2^6)$ | 4.34 | - | 9.31 | - | 7.07 | 18.8 |
| `lgamma` | $\pm[2^{-10}, 2^6)$ | 5.03 | - | 9.19 | - | 9.20 | 19.6 |
| `digamma` | $\pm[2^{-10}, 2^6)$ | 5.48 | - | 9.74 | - | 8.41 | 17.4 |
| `trigamma` | $\pm[2^{-10}, 2^6)$ | 2.97 | - | 5.81 | - | 3.66 | 11.6 |
| `tetragamma` | $\pm[2^{-10}, 2^6)$ | 3.54 | - | 7.12 | - | 4.36 | 13.9 |
| `beta` | $\pm[2^{-10}, 2^6)$ | 16.8 | - | 45.5 | - | 31.2 | 87.0 |
| `zeta` | $\pm[2^{-10}, 2^6)$ | 2.17 | - | 3.29 | - | 2.69 | 6.75 |
| `elliptic_k` | $(-1, 1)$ | 2.27 | - | 2.90 | - | 4.31 | 5.48 |
| `elliptic_e` | $(-1, 1)$ | 2.26 | - | 2.91 | - | 4.31 | 5.56 |
| `lambert_w` | $x \in [2^{-10}, 2^6)$, $k = 0$ | 3.38 | - | 5.10 | - | 3.58 | 8.46 |
| `hermite` | $x \in \pm[2^{-10}, 2^6)$, $n \in \lbrace 3, \dots, 34\rbrace$ | 46.7 | - | 85.3 | - | 71.9 | 160 |
| `assoc_legendre` | $x \in (-1, 1)$, $n \in \lbrace 3, \dots, 34\rbrace$, $m \in \lbrace 0, 1, 2, 3\rbrace$ | 96.4 | - | 97.9 | - | 163 | 172 |
| `bessel_j` | $x \in [2^{-10}, 2^6)$, $\nu \in \lbrace 0, 1, 2, 3\rbrace$ | 1259 | - | 1258 | - | 1592 | 1591 |
| `bessel_y` | $x \in [2^{-10}, 2^6)$, $\nu \in \lbrace 0, 1, 2, 3\rbrace$ | 1619 | - | 1620 | - | 2080 | 2080 |
| `bessel_i` | $x \in [2^{-10}, 2^6)$, $\nu \in \lbrace 0, 1, 2, 3\rbrace$ | 1729 | - | 1725 | - | 2265 | 2259 |
| `bessel_k` | $x \in [2^{-10}, 2^6)$, $\nu \in \lbrace 0, 1, 2, 3\rbrace$ | 5350 | - | 5349 | - | 6970 | 6969 |
| `floor` | $\pm[2^{-10}, 2^6)$ | 0.68 | 1.17 | 0.67 | 1.36 | 0.67 | 0.66 |
| `ceil` | $\pm[2^{-10}, 2^6)$ | 0.70 | 1.04 | 0.69 | 1.13 | 0.81 | 0.68 |
| `round` | $\pm[2^{-10}, 2^6)$ | 0.95 | 1.06 | 0.94 | 1.45 | 0.94 | 0.93 |
| `trunc` | $\pm[2^{-10}, 2^6)$ | 0.63 | 1.23 | 0.64 | 1.23 | 0.62 | 0.63 |
| `fract` | $\pm[2^{-10}, 2^6)$ | 0.70 | 1.43 | 0.70 | 1.43 | 0.70 | 0.69 |
| `abs` | $\pm[2^{-10}, 2^6)$ | 0.27 | 0.28 | 0.28 | 0.28 | 0.28 | 0.29 |
| `signum` | $\pm[2^{-10}, 2^6)$ | 0.48 | 0.62 | 0.48 | 0.46 | 0.47 | 0.47 |

## Complex functions

| Operation | `Complex<f32>` | `Complex<f64>` | portable `Complex<f64>` | textbook `Complex<f64>` |
|---|---|---|---|---|
| `*` | 1.17 | 2.37 | 6.87 | 0.64 |
| `/` | 1.47 | 4.50 | 10.3 | 1.72 |
| `recip` | 1.66 | 2.98 | 7.66 | 0.82 |
| `mul_add` | 3.62 | 4.79 | 8.04 | 6.92 |
| `abs` | 1.51 | 2.36 | 6.03 | - |
| `signum` | 2.35 | 4.16 | 12.0 | - |
| `hypot` | 5.37 | 14.1 | 29.2 | - |
| `sqrt` | 4.09 | 7.21 | 15.1 | 6.21 |
| `rsqrt` | 4.38 | 8.98 | 17.9 | - |
| `cbrt` | 6.49 | 14.1 | 22.2 | 34.9 |
| `exp` | 3.43 | 7.14 | 12.5 | 9.45 |
| `exp2` | 3.59 | 9.09 | 20.1 | - |
| `exp10` | 3.63 | 9.22 | 20.1 | - |
| `exp_m1` | 4.40 | 12.3 | 22.5 | - |
| `ln` | 5.09 | 9.10 | 18.9 | - |
| `log2` | 5.38 | 10.4 | 23.0 | - |
| `log10` | 5.42 | 10.9 | 23.3 | - |
| `ln_1p` | 5.76 | 11.9 | 22.8 | - |
| `log` | 11.8 | 33.2 | 62.5 | - |
| `pow` | 15.6 | 30.0 | 54.3 | - |
| `sinh` | 4.57 | 9.93 | 20.4 | - |
| `cosh` | 4.42 | 9.75 | 19.7 | - |
| `sin` | 4.88 | 10.0 | 20.1 | - |
| `cos` | 4.54 | 9.82 | 20.1 | - |
| `sin_pi` | 5.43 | 10.2 | 21.8 | - |
| `cos_pi` | 5.36 | 10.2 | 21.6 | - |
| `tanh` | 6.00 | 13.4 | 31.0 | - |
| `coth` | 5.97 | 13.1 | 30.4 | - |
| `sech` | 5.35 | 13.1 | 31.1 | - |
| `csch` | 5.94 | 13.1 | 30.2 | - |
| `tan` | 6.33 | 13.7 | 31.1 | - |
| `cot` | 6.23 | 13.3 | 30.5 | - |
| `sec` | 5.42 | 13.1 | 31.0 | - |
| `csc` | 6.29 | 13.3 | 30.4 | - |
| `sinc` | 5.73 | 14.6 | 29.5 | - |
| `atanh` | 6.87 | 13.5 | 24.8 | 11.9 |
| `acoth` | 7.01 | 13.5 | 24.6 | - |
| `atan` | 7.14 | 13.4 | 24.8 | - |
| `acot` | 7.37 | 13.8 | 24.6 | - |
| `atan2` | 10.9 | 27.9 | 39.5 | - |
| `asin` | 11.9 | 31.8 | 45.2 | 18.1 |
| `acos` | 11.8 | 31.5 | 46.5 | - |
| `asinh` | 12.6 | 32.2 | 45.6 | - |
| `acosh` | 11.8 | 31.4 | 45.8 | - |
| `acsc` | 12.7 | 34.3 | 50.5 | - |
| `asec` | 12.4 | 34.1 | 50.6 | - |
| `acsch` | 12.9 | 34.5 | 50.5 | - |
| `asech` | 12.4 | 33.8 | 50.3 | - |
| `erf` | 28.1 | 36.9 | 60.1 | - |
| `erfc` | 28.0 | 36.4 | 59.6 | - |
| `erfcx` | 20.3 | 29.4 | 45.9 | - |
| `erfi` | 28.6 | 37.1 | 60.5 | - |
| `dawson` | 15.5 | 23.8 | 39.5 | - |
| `faddeeva` | 20.5 | 28.9 | 45.9 | - |
| `gamma` | 31.2 | 113 | 190 | - |
| `lgamma` | 24.0 | 95.8 | 166 | - |
| `digamma` | 18.4 | 79.5 | 164 | - |
| `trigamma` | 17.2 | 89.2 | 198 | - |
| `tetragamma` | 19.6 | 97.9 | 191 | - |
| `beta` | 73.0 | 289 | 489 | - |
| `zeta` | 23.7 | 83.1 | 147 | - |
| `floor` | 1.26 | 1.22 | 1.22 | - |
| `ceil` | 1.27 | 1.25 | 1.25 | - |
| `round` | 2.03 | 1.70 | 1.68 | - |
| `trunc` | 1.34 | 1.10 | 1.09 | - |
| `fract` | 1.25 | 1.22 | 1.22 | - |

| Exact path of complex `mul_add` | `Complex<f64>` |
|---|---|
| addend cancelling the rounded product | 14.0 |
| factors scaled by $2^{450}$ and $2^{-450}$ | 4.75 |

## Polygamma

Orders $n \in \lbrace 3, \dots, 34 \rbrace$; the real operand and each
component of the complex operand are in $\pm[2^{-10}, 2^6)$.

| Format | Default | Portable |
|---|---:|---:|
| `f32` | 57.7 | 92.4 |
| `f64` | 111 | 229 |
| `Complex<f32>` | 256 | 432 |
| `Complex<f64>` | 601 | 1156 |

## Zeta derivatives

Orders $n \in \lbrace 3, \dots, 34 \rbrace$; the real operand and each
component of the complex operand are in $\pm[2^{-10}, 2^6)$.

| Format | Default | Portable |
|---|---:|---:|
| `f32` | 1594 | 2757 |
| `f64` | 2369 | 4407 |
| `Complex<f32>` | 13584 | 19150 |
| `Complex<f64>` | 40371 | 59727 |
