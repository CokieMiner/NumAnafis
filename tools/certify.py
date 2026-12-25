"""Run the certificates of the kernels.

Each kernel script `src/functions/logic/<family>/<kernel>.py` reads its
constants from `src/functions/logic/tables/`, certifies them and the error
sums of its proof in ball arithmetic, and fails on a violated assertion. The
scripts run in parallel with the interpreter of the project environment
(`requirements.txt`), isolated (`-I`) and without bytecode caches (`-B`), so
the kernel directories keep only sources.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "src" / "functions" / "logic"
PYTHON = ROOT / ".venv" / "bin" / "python"
# Scripts that generate constants of `tables/`: `--write` rewrites them.
GENERATORS = (
    "logarithm/log",
    "exponential/pow",
    "exponential/complex_power_fixed",
    "error/erf",
    "error/dawson",
    "error/faddeeva",
    "eulerian/gamma/gamma",
    "eulerian/polygamma/polygamma",
    "eulerian/polygamma_higher/polygamma_higher",
    "zeta/zeta/zeta",
    "zeta/zeta_deriv/zeta_deriv",
    "zeta/zeta/complex_zeta",
    "zeta/zeta_deriv/complex_zeta_deriv",
    "elliptic/elliptic",
    "lambert/lambert",
    "orthogonal/hermite/hermite",
    "bessel/bessel",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m tools certify",
        description="Run the certificates of the kernels (src/functions/logic/**/<kernel>.py).")
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help="a family, a kernel, or family/kernel (default: every certificate)")
    parser.add_argument("--write", action="store_true",
                        help="first rewrite the generated constants of tables/ (" + ", ".join(GENERATORS) + ")")
    parser.add_argument("--verbose", action="store_true", help="print the output of every certificate")
    args = parser.parse_args(argv)
    if not PYTHON.is_file():
        raise RuntimeError(f"{PYTHON.relative_to(ROOT)} not found: create it with "
                           "python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt")
    scripts = {path.relative_to(KERNELS).with_suffix("").as_posix(): path
               for path in sorted(KERNELS.rglob("*.py"))
               if "tests" not in path.relative_to(KERNELS).parts}
    named = {name: {key for key in scripts if name in (key, *key.split("/"))} for name in args.names}
    for name, keys in named.items():
        if not keys:
            raise ValueError(f"no certificate named {name}; known: {', '.join(scripts)}")
    selected = [key for key in scripts if not named or any(key in keys for keys in named.values())]

    def run(key: str, *options: str) -> tuple[str, bool, float, str]:
        start = time.monotonic()
        result = subprocess.run([PYTHON, "-I", "-B", scripts[key].name, *options], cwd=scripts[key].parent,
                                capture_output=True, text=True, check=False)
        return key, result.returncode == 0, time.monotonic() - start, result.stdout + result.stderr

    failed = 0
    if args.write:
        # Preserve dependency order while restricting rewrites to the selection.
        selected_set = set(selected)
        to_write = [key for key in GENERATORS if key in selected_set]
        if args.names and not to_write:
            raise ValueError(
                "no generator matches selection; generators: " + ", ".join(GENERATORS)
            )
        for key in to_write:
            _, passed, _, output = run(key, "--write")
            print(output.rstrip())
            if not passed:
                return 1
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        for key, passed, seconds, output in pool.map(run, selected):
            print(f"{'ok  ' if passed else 'FAIL'} {key:36} {seconds:6.1f} s")
            if args.verbose or not passed:
                print("\n".join("     " + line for line in output.rstrip().split("\n")))
            failed += not passed
    print(f"Certificates: {len(selected) - failed} passed, {failed} failed")
    return 1 if failed else 0
