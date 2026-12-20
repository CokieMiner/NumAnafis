# NumAnaFis development tools

Run from the repository root:

```sh
python3 -m tools audit
python3 -m tools audit --json
python3 -m tools audit --allows --lint indexing_slicing --prod-only
python3 -m tools audit --deny-oversized
python3 -m tools certify
python3 -m tools certify logarithm exponential/pow --verbose
python3 -m tools certify --write
cargo run --release -p num_anafis_ulp -- --help
```

| Path | Contents |
|---|---|
| `__main__.py` | The command router |
| `audit/` | `audit`: Rust structure, proofs and Markdown mathematics, imports, and the `Numeric` API ([`audit/README.md`](audit/README.md)) |
| `certify.py` | `certify`: the certificates of the kernels |
| `requirements.txt` | The environment of the certificates |
| `ulp/` | The crate `num_anafis_ulp`: ULP errors against MPFR, MPC, and Arb |

`audit` reads the sources without invoking rustc and fails on any finding;
`--json` prints them as one object.

`certify` runs the certificates of the kernels,
`src/functions/logic/<family>/<kernel>.py`, in parallel with
`.venv/bin/python -I -B`, which leaves no bytecode beside them. Create the
environment with

```sh
python3 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
```

Each certificate reads its constants from `src/functions/logic/tables/` and
fails on a violated assertion. Names select a family, a kernel, or
`family/kernel`; `--verbose` prints the certified quantities; `--write` first
rewrites the constants that `logarithm/log.py` and `exponential/pow.py`
generate.

`num_anafis_ulp` measures every function with a proved bound on sampled
operands in `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`, against the
bounds of `docs/BOUNDS.md`; names select functions, and `--list` shows them
with their bounds.
