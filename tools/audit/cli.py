"""Run every audit: Rust structure, proofs and Markdown mathematics, imports,
the `Numeric` API, lint and architecture conventions, and the tooling tree.
Any finding fails the run; `--allows` lists the lint expectations instead."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict

from . import conventions, documents, imports, math_api, structure
from .common import Finding

AUDITS = {
    "structure": structure.findings,
    "documents": documents.findings,
    "imports": imports.findings,
    "math_api": math_api.findings,
    "conventions": conventions.structure_findings,
    "tools": conventions.python_findings,
}


def _allows(options: argparse.Namespace) -> int:
    """Print the inventory of `allow` / `expect` attributes, filtered."""
    entries = [entry for entry in conventions.allows()
               if not (options.prod_only and entry.in_test)
               and not (options.test_only and not entry.in_test)
               and (options.lint is None or options.lint in entry.lints
                   or f"clippy::{options.lint}" in entry.lints)]
    findings = conventions.structure_findings()
    by_lint: Counter[str] = Counter()
    for entry in entries:
        by_lint.update(entry.lints)
    if options.json:
        print(json.dumps({
            "entries": [asdict(entry) for entry in entries],
            "by_lint": dict(sorted(by_lint.items())),
            "findings": [asdict(finding) for finding in findings],
        }, indent=2))
        return int(bool(findings))
    print(f"Allow/expect entries: {len(entries)} | findings: {len(findings)}")
    for lint, count in sorted(by_lint.items(), key=lambda item: (-item[1], item[0])):
        print(f"  {lint:58} {count}")
    if options.verbose:
        for entry in entries:
            joined = ", ".join(entry.lints)
            print(f"  {entry.path}:{entry.line} [{entry.kind}({joined})] {entry.reason}")
    for finding in findings:
        print(f"  {finding.path}:{finding.line} [{finding.kind}] {finding.detail}")
    return int(bool(findings))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m tools audit", description=__doc__)
    parser.add_argument("--json", action="store_true",
                        help="print one JSON object with the findings of each audit")
    parser.add_argument("--allows", action="store_true",
                        help="inventory the allow and expect attributes instead of auditing")
    parser.add_argument("--lint", default=None, help="with --allows, one lint name")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--prod-only", action="store_true", help="with --allows, production files only")
    scope.add_argument("--test-only", action="store_true", help="with --allows, test files only")
    parser.add_argument("--verbose", action="store_true", help="with --allows, print every entry")
    parser.add_argument("--deny-oversized", action="store_true",
                        help="fail the production files above the cohesion target that carry no exemption")
    options = parser.parse_args(argv)
    if options.allows:
        return _allows(options)
    def order(finding: Finding) -> tuple[str, int, str, str]:
        return (finding.path, finding.line, finding.kind, finding.detail)

    reports = {name: sorted(set(run()), key=order) for name, run in AUDITS.items()}
    oversized = conventions.sizes()
    reports["conventions"].extend(conventions.stale_size_exemptions(oversized))
    if options.deny_oversized:
        reports["conventions"].extend(
            Finding("oversized_source_file", review.path, 1,
                    f"{review.lines} lines exceeds the {conventions.COHESION_LIMIT}-line target")
            for review in oversized if not review.reason)
    reports["conventions"] = sorted(set(reports["conventions"]), key=order)
    if options.json:
        print(json.dumps({
            "findings": {name: [asdict(finding) for finding in findings] for name, findings in reports.items()},
            "oversized_files": [{"path": review.path, "lines": review.lines, "reason": review.reason}
                                for review in oversized],
        }, indent=2))
    else:
        for name, findings in reports.items():
            print(f"{name}: {len(findings)} findings")
            for finding in findings:
                print(f"  {finding.path}:{finding.line} [{finding.kind}] {finding.detail}")
        if oversized:
            print(f"oversized: {len(oversized)} production files above the "
                  f"{conventions.COHESION_LIMIT}-line target")
            for review in oversized:
                print(f"  {review.path} ({review.lines} lines): {review.reason or 'split required'}")
    return int(any(reports.values()))
