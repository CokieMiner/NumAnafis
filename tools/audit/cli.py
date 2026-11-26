"""Run every audit: Rust structure, proofs and Markdown mathematics, imports,
and the `Numeric` API. Any finding fails the run."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from . import documents, imports, math_api, structure

AUDITS = {
    "structure": structure.findings,
    "documents": documents.findings,
    "imports": imports.findings,
    "math_api": math_api.findings,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m tools audit", description=__doc__)
    parser.add_argument("--json", action="store_true",
                        help="print one JSON object with the findings of each audit")
    options = parser.parse_args(argv)
    reports = {name: sorted(set(run()), key=lambda finding: (finding.path, finding.line, finding.kind, finding.detail))
               for name, run in AUDITS.items()}
    if options.json:
        print(json.dumps({name: [asdict(finding) for finding in findings] for name, findings in reports.items()},
                         indent=2))
    else:
        for name, findings in reports.items():
            print(f"{name}: {len(findings)} findings")
            for finding in findings:
                print(f"  {finding.path}:{finding.line} [{finding.kind}] {finding.detail}")
    return int(any(reports.values()))
