# NumAnaFis

`num_anafis` is a standalone Rust numeric library providing proved-bound
elementary and special function kernels alongside exact multi-tier numeric
types, unified under a single `Numeric` trait.

- **Proved-bound native kernels (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`):**
  algebraic, circular and inverse circular, exponential and hyperbolic,
  logarithmic and power, error (`erf`, `erfc`, `erfcx`, `erfi`, `dawson`,
  `faddeeva`), Eulerian (`gamma`, `lgamma`, `digamma`, `trigamma`,
  `tetragamma`, `polygamma`, `beta`), and Riemann zeta (`zeta`, `zeta_deriv`)
  functions in real and complex formats; plus real elliptic (`elliptic_k`,
  `elliptic_e`), Lambert (`lambert_w`), orthogonal polynomial (`hermite`,
  `assoc_legendre`), and Bessel (`bessel_j`, `bessel_y`, `bessel_i`, `bessel_k`)
  functions.
- **Exact multi-tier types (`Real`, `Complex`, `Number`):** integers, reduced
  rationals, approximate floats, and complex pairs backed by the active scalar
  backend (`IntType`, `RationalType`, `FloatType` - native `i64`,
  `i64 / NonZeroU64`, and `f64` by default). Exact arithmetic and identities
  stay exact while they fit in the active backend, with zero panicking APIs.
- **One unified trait (`Numeric`):** write generic numeric code once and run it
  across primitive floats, native complex numbers, and exact multi-tier types.
- **`no_std` native core:** with the default native backend, the library builds
  without `std` or a global allocator using inline values and bounded stack
  workspaces.

## Installation

Add `num_anafis` to your `Cargo.toml`:

```toml
[dependencies]
num_anafis = "0.1"
```

For `no_std` targets (no global allocator required):

```toml
[dependencies]
num_anafis = { version = "0.1", default-features = false }
```

| Feature | Default | Behavior |
|---|---|---|
| `std` | yes | Enables runtime hardware FMA dispatch (`x86`/`x86_64`) and standard library integrations |

Without `std`, targets with compile-time IEEE-754 hardware FMA (detected by
`build.rs`, including `x86`/`x86_64` with `+fma`, `AArch64`, `RISC-V`,
`PowerPC`, `LoongArch`, and `SystemZ`) still use hardware FMA instructions
directly; targets without hardware FMA fall back to Boldo–Melquiond software
FMA and `Dekker` multiplication. `sqrt` uses target instructions from
`core::arch` (`x86` SSE2, `AArch64` NEON, `wasm32` SIMD128) with a portable
integer fallback elsewhere, alongside portable rounding. The error bounds in
[BOUNDS.md](https://github.com/CokieMiner/NumAnaFis/blob/main/docs/BOUNDS.md) cover both builds.

## Usage

### Native real and complex kernels

Every numeric type implements [`Numeric`](https://github.com/CokieMiner/NumAnaFis/blob/main/docs/API.md#numeric). On `f32` and
`f64`, call the trait form `Numeric::fn_name(&x)` because `std`'s inherent
methods share the same names. On `Complex<T>`, `Real`, and `Number`, methods
are also available directly.

```rust
use num_anafis::{Complex, Numeric};

let log_two = Numeric::log2(&8.0_f64);
let scaled_erfc = Numeric::erfcx(&10.0_f64);
let z = Complex { re: 1.0_f64, im: 0.5 };
let w = z.exp();
let f = z.faddeeva();

assert_eq!(log_two, 3.0);
assert!(scaled_erfc.is_finite() && scaled_erfc > 0.0);
assert!(w.re.is_finite() && w.im > 0.0);
assert!(f.re.is_finite() && f.im.is_finite());
```

### Generic numeric code

```rust
use num_anafis::{Complex, Numeric, r};

fn trig_identity<T: Numeric>(value: &T) -> T {
    let (sine, cosine) = value.sin_cos();
    sine.hypot(&cosine)
}

let real = trig_identity(&0.75_f64);
let complex = trig_identity(&Complex { re: 0.75_f64, im: 0.25 });
let exact = trig_identity(&r(1, 2));

assert!((real - 1.0).abs() < 1e-15);
assert!((complex.re - 1.0).abs() < 1e-15 && complex.im.abs() < 1e-15);
assert!(exact.is_finite());
```

### Exact multi-tier numbers

`Number` unifies the real and complex domains through the active backend
(`IntType`, `RationalType`, `FloatType`); `Real` and `Complex` expose the typed
real and complex tiers directly.

```rust
use num_anafis::{Number, c, i, n, r};

let fraction: Number = n(2) / n(3);
assert_eq!(fraction, r(2, 3));
assert_eq!(r(4, 9).sqrt(), r(2, 3));
assert_eq!(r(-4, 9).sqrt(), c(0, r(2, 3)));
assert_eq!(i() * i(), n(-1));
assert_eq!(n(5).gamma(), n(24));
assert!(n(2.0).is_float() && n(2.0).is_int());

// Checked exact arithmetic returns None instead of falling back or wrapping.
assert_eq!(r(1, 2).checked_add(&r(1, 3)), Some(r(5, 6)));
assert_eq!(n(i64::MAX).checked_add(&n(1)), None);
assert_eq!(n(2).checked_pow(&n(63)), None);
assert_eq!(n(1).checked_div(&n(0)), None);
```

Constructor shortcuts:

- `n(value)` builds a `Number` from an integer, rational, or float.
- `r(numer, denom)` builds a reduced exact rational (a zero denominator yields NaN).
- `c(real, imag)` builds a complex `Number`.
- `i()` builds the exact imaginary unit.

## Semantics and guarantees

- **Exactness and overflow:** Exact division, integer powers, perfect roots,
  factorials through `20!`, rational values of `sin_pi`/`cos_pi`, exact `zeta`
  cells, `bessel_j`/`bessel_i` at zero, and exact integer-degree `hermite` and
  `assoc_legendre` cells stay exact when the active backend can hold them. With
  the default native backend, exact arithmetic and powers beyond capacity fall
  back to `FloatType` on the projected operands, and `checked_*` methods return
  `None` so a caller can decline instead. Approximate floats such as `n(2.0)` stay in the float tier
  even when mathematically integral.
- **Branch cuts and signed zero:** Complex logarithms, roots, inverse
  functions, and non-integer powers use principal branches with signed zero
  selecting the cut side (following C11 Annex G where applicable). Real `cbrt`
  keeps the real root for negative inputs. `Number` promotes real inputs to the
  complex domain when leaving the real domain; `Real` returns NaN.
- **Unproved functions:** Functions in `Numeric` that do not yet have a proved
  native kernel return NaN rather than an uncertified approximation.
- **Equality and hashing:** `Number`, `Real`, and `Complex` implement
  `PartialEq` and `PartialOrd` because NaN is unordered; equal finite values
  hash identically across tiers (`1`, `1/1`, `1.0`).

## Planned features

- **`mp` backend:** optional arbitrary-precision backend swapping `IntType`,
  `RationalType`, and `FloatType` (and the scalar functions behind `Real`,
  `Complex`, and `Number`) to multi-precision types.
- **`clifford`:** optional real Clifford / geometric algebras (dynamic and
  fixed-signature multivectors, conformal geometric algebra, and multivector
  `Numeric` evaluation).

## Documentation and examples

- [docs/API.md](https://github.com/CokieMiner/NumAnaFis/blob/main/docs/API.md) - compact public Rust API reference
- [docs/BOUNDS.md](https://github.com/CokieMiner/NumAnaFis/blob/main/docs/BOUNDS.md) - proved ULP error bounds for every kernel
- [docs/PERF.md](https://github.com/CokieMiner/NumAnaFis/blob/main/docs/PERF.md) - measured scalar latency against `std` and textbook formulas
- [tools/README.md](https://github.com/CokieMiner/NumAnaFis/blob/main/tools/README.md) - certificate runner, ULP checker, and repository audits
- [examples/example.rs](https://github.com/CokieMiner/NumAnaFis/blob/main/examples/example.rs) - runnable walkthrough (`cargo run --example example`)

```sh
cargo run --example example
cargo test --lib
cargo test --lib --no-default-features
cargo test --doc
```

## License

Licensed under the [Apache-2.0](https://github.com/CokieMiner/NumAnaFis/blob/main/LICENSE) license.
