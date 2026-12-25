# NumAnaFis contribution guide

NumAnaFis (`num_anafis`) is a standalone Rust numeric library combining exact
numeric types with proved-bound elementary and special function kernels.
`Numeric` is its single contract, implemented by `f32`, `f64`, `Complex<f32>`,
`Complex<f64>`, `Real` (integer, reduced rational, or float), `Complex`
(`Complex<Real>`), and `Number` (real or complex).

## Layout

| Path | Contents |
|---|---|
| `src/traits/` | `Numeric` contract (domains, branches, special values); `NonZeroU64Ext` |
| `src/types/` | `Number`, `Real`, `Complex<T>`: exact identities, projection to native kernels, inherent forwarders |
| `src/functions/api/` | `Numeric` and complex operators for native formats |
| `src/functions/logic/` | Kernels: `shared/` primitives, one folder per family, `tables/` certified constants |
| `src/{types,functions}/tests/` | Layer tests (`support.rs` + one file per kernel) |
| `bench/`, `tools/ulp/` | `num_anafis_bench` (timings) and `num_anafis_ulp` (ULP checks against MPFR, MPC, Arb) |
| `tools/` | `python3 -m tools audit` and `python3 -m tools certify` |
| `docs/` | `API.md`, `BOUNDS.md`, and `PERF.md` |

Only `num_anafis` is a default workspace member; `bench/` and `tools/ulp/` build
GMP, MPFR, and MPC on first use.

## Values and layering

- Exact values stay exact: denominator 1 reduces to an integer, and a float never becomes exact.
- No public API panics: integer ops wrap, rational overflow falls back to float, and `checked_*` and `RationalType::{new, from_parts}` return `None`. `NonZeroU64Ext` proves exact quotients without division checks.
- Discrete orders/branches use `round(Re(arg))` (ties away from zero); continuous arguments keep imaginary parts.
- Types implement `PartialEq` and `PartialOrd` only (NaN); equal finite values hash equally across tiers.
- `functions/` owns all native behaviour (domains, cuts, special values, signed zeros, scaling); `types/` owns exactness and binary64 projection; `Number` promotes to complex where the real result is NaN for non-NaN inputs. On `f32`/`f64`, call `Numeric::name(&x)` (inherent `std` methods shadow the trait).

## Accuracy and hardware FMA

- Every function and format has a proved ULP bound over its whole domain (every branch, special value, and final rounding), listed in `docs/BOUNDS.md` and checked by `tools/ulp`.
- Aim near 0.5 ULP (1–2 ULP is acceptable when clearly faster); hot paths run `f32` in `f32` and `f64` in `f64` with no correct-rounding fallback. Widening, double words, `Wide`, or cold 256-bit `Quad` (`shared/quad.rs`) need a reason in the proof.
- ULPs use the exact value (upper binade at powers of two). Complex bounds are per component, with mixed bounds on cancelling curves. Special values follow explicit rules (C11 Annex G for complex).
- Never call glibc `fma`/`fmaf`. `build.rs` detects hardware FMA across IEEE-754 FMA targets in both `std` and non-test `no_std`. Use hardware FMA everywhere possible (`Kernel::evaluate` / `Kernel::evaluate_cold` and `Fused::mul_add`), falling back to `Dekker` / Boldo–Melquiond software FMA only when unavailable; never hardcode `Dekker`.
- Without `std`, `sqrt` uses target intrinsics (`core::arch` SSE2, NEON, SIMD128) and portable integer kernels elsewhere and in unit tests, alongside portable rounding; proofs cover both builds.

## Kernels, proofs, and Markdown math

- Every `<kernel>.rs` with arithmetic has `<kernel>.md` beside it (and `<kernel>.py` when certifying constants/bounds); only `tables/` and `PROOF_EXEMPT` (`tools/audit/documents.py`) are exempt. `python3 -m tools certify [name] [--write]` runs certificates (`.venv/bin/python -I`, python-flint).
- Name pure 256-bit `Quad` cold files `*_quad.rs`; use `*_cold.rs` when mixing `Wide`/`FixedPower` and `Quad`.
- Proofs open with `# Title` and a contract table (`Format | Bound`, or `Helper | Hypotheses | Guarantee`), followed by hypotheses, domain partition, errors, and bounds. Keep paragraphs $\le 4\text{--}5$ lines, display key equations in `$$` blocks, use `###` per regime and tables for error budgets, and use uniform notation (`0.5 + 2^{-k}`, `binary64`/`binary32`). Proofs contain only descriptive mathematics (no opinions, samples, measurements, hashes, provenance, or review notes) and are never weakened.
- Rounded constants are `Tables` associated `const` items in `logic/tables/<family>/` named `<KERNEL>_<NAME>` (`constants.rs` unprefixed for shared ones), stored as `const` arrays by value (`&[T; N]` only for large integer tables); exact scalars stay in the kernel.
- GitHub Markdown math (in `.md` and doc comments): inline `$...$` on one line with no inner spaces; display `$$` on its own line; never `\(...\)`, `\[...\]`, or `math` fences. Use `\ast`, letter-attached subscripts (`\operatorname{RN_{53}}`), `\thinspace`/`\lbrace` instead of `\` before ASCII punctuation, and `\vert` inside table cells.

## Code and modules

- Numeric code is `no_std`, non-allocating, fixed-stack, and infallible after one validation/dispatch. Unproved functions return NaN; no `todo!()`, `unimplemented!()`, or placeholder branches.
- Order files top-to-bottom by execution: public traits/impls → validation and fast kernels → cold/outlined kernels → evaluation/reconstruction helpers → leaf helpers. Stay near $\le 600$ lines or document the cohesion reason in `SIZE_EXEMPT` (`tools/audit/conventions.py`).
- Reuse `shared/` and lower DAG layers; avoid thin wrappers or unnecessary small functions ($\le 5$ body lines) — prefer slightly repeated inline code outside trait methods, core primitives, and genuinely reused helpers.
- Minimize `#[expect]`/`#[allow]`: narrow, with `reason`, only for performance or to avoid splitting a cohesive function; never suppress `dead_code`. Every `unsafe` needs a `SAFETY` proof and one file-level `#![expect(unsafe_code, reason = "...")]`. Casts need 32/64-bit range proofs.
- Check generated code (LLVM IR, assembly, stack frames — avoid `STACK_PROBE` and cold-branch over-inlining in hot dispatchers) without trading away proved invariants. Default x86 `std` builds carry both `Fma` and `Dekker` instantiations for runtime dispatch; use `-C target-cpu=x86-64-v3` for size/timing work and keep one baseline build for portable coverage.
- `mod.rs` holds only docs, `use super::...`, `mod`, `pub use`, and optional final `#[cfg(test)] mod tests;`. Keep modules private (no `pub mod`, `pub(crate)`, `pub(super)`, `pub(in ...)`), cross subsystems only through facades, no wildcards, no inline qualified paths outside macros. The only exported free functions are `n`, `r`, `c`, `i`.
- Family folders mirror across `logic/`, `tables/`, `tests/`, and `tools/ulp/src/families/`, following a strict bottom-up DAG: `tables` $\to$ `shared` $\to$ `circular`/`logarithm`/`exponential` $\to$ `algebraic`/`hyperbolic`/`area` $\to$ `error`/`eulerian`/`zeta`/`elliptic`/`lambert`/`orthogonal`/`bessel`.

## Tests and verification

- Tests live only in layer `tests/` directories (`functions/tests/`: proptests first — symmetries, binary64 vs `std`/exact, binary32 vs binary64 — then at most three specialized tests for special values and hard cases). Portable kernels match `std` bit for bit.

```text
cargo fmt --all
cargo clippy -p num_anafis --all-targets --all-features -- -D warnings
cargo clippy -p num_anafis --lib --no-default-features -- -D warnings
cargo clippy -p num_anafis_bench -p num_anafis_ulp --all-targets -- -D warnings
cargo test -p num_anafis --lib
cargo test -p num_anafis --lib --no-default-features
cargo test -p num_anafis --doc
python3 -m tools audit
python3 -m tools certify
```

- ULP verification: `cargo run --release -p num_anafis_ulp` (optional names, `--list`, `--inputs`, `--exhaustive`).
- Benchmarks (`docs/PERF.md` keeps the least median of 3 pinned runs):
  `taskset -c 2 cargo bench -p num_anafis_bench [--no-default-features] --bench functions|comparisons -- --sample-count 1000`.
- A new kernel updates `tools/ulp/src/families/`, `docs/BOUNDS.md`, `bench/benches/functions.rs`, and `docs/PERF.md`.
