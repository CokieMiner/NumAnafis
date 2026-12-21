# NumAnaFis contribution guide

NumAnaFis (`num_anafis`) is a standalone Rust numeric library combining exact
numeric types with proved-bound elementary and special function kernels.
`Numeric` is its single function contract, implemented by `f32`, `f64`,
`Complex<f32>`, `Complex<f64>`, `Real` (exact integer, reduced rational, or
float), `Complex` (`Complex<Real>`), and `Number` (a real or complex value).

## Layout

| Path | Contents |
|---|---|
| `src/traits/` | `Numeric`, with the domain, branch, and special-value contract of every function; `NonZeroU64Ext` |
| `src/types/` | `Number`, `Real`, `Complex<T>`: exact arithmetic and identities, projection to the native kernels, inherent forwarders |
| `src/functions/api/` | `Numeric` and the complex operators of the native formats |
| `src/functions/logic/` | Kernels: `shared/` building blocks, one folder per family, `tables/` with the certified constants |
| `src/{types,functions}/tests/` | Tests of each layer |
| `bench/`, `tools/ulp/` | Crates `num_anafis_bench` (time per call against `std` and textbook formulas) and `num_anafis_ulp` (ULP errors against MPFR, MPC, and Arb) |
| `tools/` | `python3 -m tools audit` (organization, proofs, Markdown mathematics, API surfaces) and `python3 -m tools certify` (kernel certificates) |
| `docs/` | `API.md` (public API), `BOUNDS.md` (proved bounds), and `PERF.md` (time per call) |

The three crates are members of the AnaFisLibs workspace; of the three, only
`num_anafis` is a default member (the other two build GMP, MPFR, and MPC on
first use).

## Values

- Exact values stay exact: a rational with denominator one is an integer, and a float never becomes exact.
- Operators and numeric methods never panic: integer operators wrap, a rational result beyond native capacity is the float operation, and `checked_*` returns `None`. Only the validating `RationalType` constructors panic.
- `NonZeroU64Ext` proves each exact quotient in the kernel, so callers need no division check.
- Derivative orders and Lambert branches use `round(Re(argument))`, ties away from zero; continuous arguments keep their imaginary parts.
- The types implement `PartialEq` and `PartialOrd` only (NaN); equal finite values hash equally in every tier.

## Layering

- `functions/` owns all native function behaviour: domains, cuts, special values, signed zeros, scaling.
- `types/` owns exactness only: exact identities, exact zero components, and the projection to the binary64 kernel.
- `Number` keeps a real result and evaluates the complex embedding where the real result is NaN for non-NaN arguments.
- On `f32` and `f64`, call `Numeric::name(&x)`: with `std` their inherent methods shadow the trait.

## Accuracy

- Every function and format has a proved ULP bound over its whole domain, every branch, special value, and final rounding included. `docs/BOUNDS.md` lists the bounds and `tools/ulp` checks them; sampling finds counterexamples but proves nothing.
- Aim close to 0.5 ULP; 1-2 ULP is acceptable when it keeps a kernel clearly faster. Kernels run one fast path with no correct-rounding fallback; the speed references are glibc, musl, LLVM libc, and CORE-MATH.
- `f32` computes in `f32` and `f64` in `f64`. Widening, or a second `f64` word, needs a reason in the proof; two words are the limit.
- ULPs are taken at the exact value, with the upper binade at powers of two. Complex bounds are per component; a component that cancels on a curve of operands gets a mixed bound, half an ULP plus a stated fraction of an ULP of its cancelling terms. Special values follow explicit rules (C11 Annex G for complex values).
- Without `std`, `sqrt` takes the target's root instruction from `core::arch` (x86 SSE2, `AArch64` NEON, wasm32 SIMD128), and portable integer kernels replace it elsewhere and in the unit tests, and replace `fma` and the rounding functions; the proofs cover both builds.

## Kernels and proofs

- `<kernel>.rs` has its proof `<kernel>.md` beside it, and `<kernel>.py` when an interval or exact computation certifies a constant or bound. `python3 -m tools certify` runs the certificates (`.venv/bin/python -I`, python-flint); a family, a kernel, or `family/kernel` selects them, and `--write` regenerates the constants a certificate defines.
- Kernels are generic over `Multiplier` (`Fma`, `Dekker`); `Kernel::evaluate` selects one, and the proofs cover both.
- A proof opens with a level-one title and a contract table (bounds per format for public functions; `Helper | Hypotheses | Guarantee` for internal building blocks), then states hypotheses, domain partition, approximation and rounding errors, and final bounds. Keep paragraphs short ($\le 4\text{--}5$ lines), display key identities, remainders, and error sums in `$$` blocks, use `###` per regime instead of long bullets, prefer tables for error budgets, and use uniform spacing (`0.5 + 2^{-k}`) and format casing (`binary64`/`binary32`). Proofs hold only mathematics (no measurements, samples, hashes, provenance, or review notes) and are never weakened.
- Rounded constants are associated constants of `Tables` in `logic/tables/<kernel>.rs`, named `<KERNEL>_<NAME>`; `constants.rs` holds the shared ones, unprefixed. Tables are direct `const` `f64` arrays by value (`&[T; N]` only where a slice reference is needed for large integer tables). Exact scalars stay in the kernel.
- Files without arithmetic have no proof: `tables/` and the files in `PROOF_EXEMPT` (`tools/audit/documents.py`).

## Mathematics in Markdown and doc comments

Write mathematics as GitHub renders it: inline `$...$` on one line, with no
space inside the delimiters; display mathematics between lines that hold only
`$$`; never `\(...\)`, `\[...\]`, or a `math` fence. Inside mathematics write
`\ast` for `*`, attach subscripts to a letter (`\operatorname{RN_{53}}`), write
`\thinspace` and `\lbrace` rather than a backslash before ASCII punctuation, and
write `\vert` for `|` in a table cell.

## Code

- Numeric code allocates nothing, uses fixed stack storage, and builds in `no_std`; the benchmarks and the ULP checker are exempt.
- Validate once, dispatch once, then run infallible kernels. Unproved functions return NaN; no `todo!()`, `unimplemented!()`, or placeholder branches.
- Every `unsafe` block has a `SAFETY` comment proving the conditions it relies on; a file with unsafe code has one file-level `#![expect(unsafe_code, reason = "...")]`.
- Lint expectations are narrow and have a `reason`; never `allow` or `expect` `dead_code`. The three manifests carry the same lint tables.
- Casts need a range proof that holds on 32-bit and 64-bit targets.
- Optimize the mathematics and the data flow first, and check the generated code (LLVM IR or assembly); never trade a proved invariant for a micro-optimization.
- A default x86 build with `std` and without the `fma` target feature carries two instantiations of every kernel, the fused one entered through the run-time check and the `Dekker` one: 62% of the emitted instructions. This is the price of the `ifunc`-style dispatch and is deliberate. Build with `-C target-cpu=x86-64-v3` (or `+fma`) for size and timing work, and keep one build without it so the portable path stays exercised.
- Order code by execution: validation, dispatch, evaluation, reconstruction, helpers, leaf kernels. Production files stay within about 600 lines; a file above it is either split or listed in `SIZE_EXEMPT` of `tools/audit/conventions.py` with the reason it is reviewed whole (a kernel is one proof, a `Numeric` impl one trait contract).

## Modules

- `mod.rs` holds only documentation, `use super::...`, `mod`, `pub use`, and a final `#[cfg(test)] mod tests;`.
- Modules are private and export through `pub use`: never `pub mod`, `pub(crate)`, `pub(super)`, or `pub(in ...)`. Public interfaces go in `api/`, internals in `logic/`.
- Imports cross subsystems through facades, never `super::sibling::Item`; no wildcard imports and no qualified paths outside macros.
- Kernel families under `src/functions/logic/` follow a strict bottom-up dependency DAG: `tables` $\to$ `shared` $\to$ `circular`/`logarithm`/`exponential` $\to$ `algebraic`/`hyperbolic`/`area` $\to$ `error`/`eulerian`/`zeta` (see `src/functions/logic/mod.rs`).
- The only exported free functions are the constructor shortcuts `n`, `r`, `c`, and `i`.

## Tests

- Each layer has one `tests/` directory; production files hold no test code. Tests reach internals through the layer's modules and share helpers in `support.rs`.
- `functions/tests/` has one file per kernel. A file holds its proptest properties first, stated as generally as possible and in this order: symmetries, binary64 against `std` or exact references, binary32 against binary64. At most three specialized tests follow (special-value tables, then hard cases). Portable kernels match `std` bit for bit. Run both builds.

## Verification

```text
cargo clippy -p num_anafis --all-targets --all-features -- -D warnings
cargo clippy -p num_anafis --lib --no-default-features -- -D warnings
cargo clippy -p num_anafis_bench -p num_anafis_ulp --all-targets -- -D warnings
cargo test -p num_anafis --lib
cargo test -p num_anafis --lib --no-default-features
cargo test -p num_anafis --doc
python3 -m tools audit
python3 -m tools certify
```

`cargo run --release -p num_anafis_ulp` checks every proved bound against MPFR,
MPC, and Arb (names select functions; `--list`, `--inputs`, `--exhaustive`).

`bench/` has two benchmarks over the operand domains of `bench/src/operands.rs`:
`functions` times every function in each format with a kernel and the `std`
function of `f32` and `f64` (one module per function), and `comparisons` times
textbook complex formulas and the exact path of complex `mul_add`. `docs/PERF.md`
holds the least median of three runs of each, pinned to one core:

```text
taskset -c 2 cargo bench -p num_anafis_bench --bench functions -- --sample-count 1000
taskset -c 2 cargo bench -p num_anafis_bench --no-default-features --bench functions -- --sample-count 1000
taskset -c 2 cargo bench -p num_anafis_bench --bench comparisons -- --sample-count 1000
```

A new kernel adds its bounds to its family under `tools/ulp/src/families/`
and to `docs/BOUNDS.md`, its function to `bench/benches/functions.rs`, and its
row to `docs/PERF.md`.
