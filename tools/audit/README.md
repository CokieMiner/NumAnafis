# Repository audits

`python3 -m tools audit` checks mechanical organization rules that are cheap to
review before Cargo runs. Zero findings exit with status 0, any finding with
status 1. `--json` prints one object with `"findings"` (keyed by `structure`,
`documents`, `imports`, `math_api`, `conventions`, and `tools`) and
`"oversized_files"`.
`--allows` inventories the `allow` and `expect` attributes instead
(`--lint`, `--prod-only`, `--test-only`, `--verbose`), and `--deny-oversized`
turns the sizes of the files that carry no exemption into findings.

| File | Contents |
|---|---|
| `cli.py` | Runs the audits and reports their findings |
| `common.py` | The crates and their Rust sources; the finding record |
| `rust_source.py` | The Rust scanner: masked comments and literals, attributes, top-level items |
| `structure.py` | The structure audit |
| `documents.py` | The documents audit |
| `imports.py`, `import_parser.py` | The imports audit; use trees, import order, and module paths |
| `math_api.py` | The `math_api` audit |
| `conventions.py` | The lint, architecture, file-size, and Python tooling checks |

## Scope

The Rust checks cover every crate of the repository, listed in `CRATES`
(`common.py`): the library (`src/`, `examples/`), the benchmarks
(`bench/benches/`), and the ULP checker (`tools/ulp/src/`). External crate
names come from all their manifests, and `crate::` resolves within the crate
that contains the file.

## Checks

**Structure** (`structure.py`): module registries
(`mod.rs`, `lib.rs`) hold only documentation, `use super::...`, `mod`,
`pub use`, and the final `#[cfg(test)] mod tests;`; no `pub mod` or restricted
visibility; no exported free functions other than the constructor shortcuts;
test code only in `tests.rs` or `tests/`.

**Proofs** (`documents.py`): every kernel `<name>.rs` under
`src/functions/logic/` has `<name>.md` beside it, except the files listed in
`PROOF_EXEMPT` with their reason; every proof or certificate has its kernel,
and every certificate `<name>.py` its proof. The files of `tables/` hold
constants only, and each is read by a certificate. Proofs open with a
level-one title and contain no development material (measurements, samples,
benchmarks, provenance).

**Mathematics in Markdown** (`documents.py`), for every `.md` file outside
hidden and build directories and for the doc comments of every Rust source
(`AGENTS.md` applies the same rules to both): inline mathematics is `$...$` on one line with
no space inside the delimiters; display mathematics stands between `$$` lines;
`\(`, `\[`, and `math` fences are rejected. Since GitHub's Markdown parser can
read some characters inside mathematics as syntax, these are rejected too: `*`
(write `\ast`), `_` after a symbol (attach the subscript to a letter, as in
`\operatorname{RN_{53}}`), a backslash before ASCII punctuation such as `\,`
or `\{` (write `\thinspace`, `\lbrace`), and `|` inside mathematics in a table
row (write `\vert`).

**Conventions** (`conventions.py`): every `allow` and `expect` carries a
literal `reason`, `dead_code` is never suppressed, run-time CPU detection and
`#[target_feature]` selection stay in `shared/`, no `todo!` or `unimplemented!`
remains, and the tooling tree parses, keeps `__init__.py` to documentation and
imports, imports names explicitly, and holds no tests. Production files above
the 600-line cohesion target are listed with the reason they are reviewed
whole (`SIZE_EXEMPT`); `--deny-oversized` fails the ones that carry none, and
an exemption whose file is gone or now fits is a `stale_size_exemption`.

**Imports** (`imports.py`, `import_parser.py`):
grouping and order (`core`/`std`, `alloc`, external crates, `crate::`,
`super::`, child modules, separated by one blank line), duplicates, wildcards,
facade boundaries (no `super::sibling::Item`, no `crate::` path within the
same subsystem, `logic` reached only through its parent), and inline qualified
paths outside macros.

**Mathematical API** (`math_api.py`): the `Numeric` trait against the method
lists of the `numeric_methods!` forwarders (each group's arity must match the
trait signature) and the method table of `docs/API.md`. A missing source file
is a finding.

Cargo and Clippy remain the authority for compilation, lints, and safety;
numerical tests and proofs establish behaviour.
