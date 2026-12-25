"""Lint attributes, architecture gates, file size, and the Python tool tree.

`allows()` inventories every `allow` / `expect` attribute so that the lint
expectations can be reviewed as a list; `structure_findings()` requires a
literal `reason` on each, rejects `dead_code` suppression, keeps run-time CPU
detection and `#[target_feature]` selection inside `shared/`, and rejects
`todo!` / `unimplemented!` placeholders; `python_findings()` checks the tooling
tree (syntax, pure `__init__.py` facades, explicit imports, no test code);
`sizes()` reports production files over the cohesion target, each with the reason
it is reviewed whole or the mark that it must be split.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from .common import Finding, ROOT, is_test_path, rust_source_paths
from .rust_source import attributes, clean_rust_code, matching_delimiter

# The cohesion target of `AGENTS.md` ("about 600 lines"); reported, not failed,
# because splitting a file to reach it is never a reason on its own.
COHESION_LIMIT = 600
# The production files above the target that are reviewed whole, with the reason
# a split costs more than it buys: the proof beside a kernel states its
# mathematics in one document, a `Numeric` block is one trait contract, and the
# two Arb modules would have to export the wrappers and layout they share.
SIZE_EXEMPT = {
    "src/functions/logic/algebraic/norm.rs":
        "norm, direction, sqrt, and rsqrt share `SquareRoot` and read against one proof",
    "src/functions/logic/bessel/bessel_ordinary.rs":
        "ordinary Bessel J and Y share the continuous-order regimes and one proof",
    "src/functions/logic/error/complex_error.rs":
        "the component selectors and both precisions read against one branch table",
    "src/functions/logic/eulerian/beta/complex_beta_series.rs":
        "the separated-pole series tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/eulerian/gamma/complex_gamma.rs":
        "fast, slight, huge, and fixed tiers of complex gamma read against one proof",
    "src/functions/logic/eulerian/polygamma_higher/complex_polygamma_fourier.rs":
        "the Fourier reflection tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/eulerian/polygamma_higher/complex_polygamma_higher_cold.rs":
        "the cold tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/eulerian/polygamma_higher/complex_polygamma_higher_wide.rs":
        "the wide tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/exponential/exp.rs":
        "all three bases, expm1, and `Power` share one reduction and one proof",
    "src/functions/logic/hyperbolic/tangent.rs":
        "complex tan, cot, tanh, and coth share one quotient kernel and one proof",
    "src/functions/logic/orthogonal/legendre/legendre_continuous.rs":
        "the continuous-order Legendre regimes read against one proof",
    "src/functions/logic/zeta/zeta/complex_zeta_rs.rs":
        "the Riemann-Siegel and fixed-point cold tiers of complex zeta read against one proof",
    "src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_cauchy.rs":
        "the Cauchy tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_cold.rs":
        "the cold tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_f32.rs":
        "the single-precision tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_fast.rs":
        "the fast tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_jet.rs":
        "the jet tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_lhp.rs":
        "the large-height tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/zeta/zeta_deriv/complex_zeta_deriv_rs.rs":
        "the Riemann-Siegel jet tier of one kernel; a split file needs a proof of its own",
    "src/functions/logic/zeta/zeta_deriv/zeta_deriv_neg_cold.rs":
        "the cold negative-axis tier of one kernel; a split file needs a proof of its own",
    "src/types/logic/complex/numeric.rs":
        "one `impl Numeric for Complex`; the trait contract is reviewed as one block",
    "src/types/logic/real/numeric.rs":
        "one `impl Numeric for Real`; the trait contract is reviewed as one block",
    "tools/ulp/src/arb.rs":
        "`Ball` and `Disc` share the six-word Arb ABI structs and clear them on drop",
    "tools/ulp/src/families/zeta/zeta_deriv/gates.rs":
        "the impl calls four predicates and all twelve share `log2_sum2`; a split must export helpers",
}
# ISA and CPU-feature selection lives with the multiplier and root kernels.
ARCH_DIRECTORY = "src/functions/logic/shared"
LINT_RE = re.compile(r"\b(allow|expect)\s*\(")
REASON_RE = re.compile(r'reason\s*=\s*(?:"((?:\\.|[^"\\])*)"|r(#*)"(.*?)"\2)', re.DOTALL)
LINT_NAME_RE = re.compile(r"^\s*(?:::)?(?:[a-z_][a-z0-9_]*::)*[a-z_][a-z0-9_]*\s*$")
TARGET_FEATURE_RE = re.compile(r"\btarget_feature\s*\(")
CPU_DETECT_RE = re.compile(r"\bis_[A-Za-z0-9_]+_feature_detected\s*!")
PLACEHOLDER_RE = re.compile(r"\b(?:todo|unimplemented)\s*!\s*[\(\[\{]")
EXCLUDED_TOOL_DIRECTORIES = {"__pycache__", "data"}


@dataclass(frozen=True)
class AllowEntry:
    """One `allow` or `expect`: where it is, what it suppresses, and why."""

    kind: str
    path: str
    line: int
    lints: tuple[str, ...]
    reason: str
    in_test: bool


@dataclass(frozen=True)
class SizeReview:
    """One production file above the target: its size and why it is whole."""

    path: str
    lines: int
    reason: str


def lint_attributes(text: str) -> list[tuple[str, int, tuple[str, ...], str]]:
    """Every `allow` / `expect` of one file: kind, line, lints, and reason.

    Matches `allow(` / `expect(` in the masked attribute (so comments and string
    literals such as `reason = "..."` or `#[doc = "..."]` cannot trigger false
    positives), then reads the matched body from `Attribute.raw` to recover the
    literal reason."""
    result = []
    for attribute in attributes(text):
        line = text.count("\n", 0, attribute.start) + 1
        masked = clean_rust_code(attribute.raw, scrub_attributes=False)
        for match in LINT_RE.finditer(masked):
            opening = match.end() - 1
            closing = matching_delimiter(masked, opening, "(", ")")
            if closing is None:
                continue
            body = attribute.raw[opening + 1:closing]
            reason_match = REASON_RE.search(body)
            reason = (
                (reason_match[1] if reason_match[1] is not None else reason_match[3]).strip()
                if reason_match else ""
            )
            lint_body = clean_rust_code(REASON_RE.sub("", body), scrub_attributes=False)
            lints = tuple(part.strip() for part in lint_body.split(",")
                          if LINT_NAME_RE.match(part))
            result.append((match[1], line, lints, reason))
    return result


def allows() -> list[AllowEntry]:
    """The `allow` and `expect` attributes of every crate, with their reasons."""
    entries = []
    for path in rust_source_paths():
        relative = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        in_test = is_test_path(path)
        try:
            parsed = lint_attributes(text)
        except ValueError:
            continue
        for kind, line, lints, reason in parsed:
            entries.append(AllowEntry(kind, relative, line, lints, reason, in_test))
    return sorted(entries, key=lambda entry: (entry.path, entry.line))


def structure_findings() -> list[Finding]:
    """Lint reasons, `dead_code` suppression, architecture selection, placeholders."""
    findings = []
    for path in rust_source_paths():
        relative = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        try:
            entries = lint_attributes(text)
        except ValueError as error:
            findings.append(Finding("unparsed_rust_attribute", relative, 1, str(error)))
            continue
        for kind, line, lints, reason in entries:
            if not reason:
                findings.append(Finding(f"{kind}_without_reason", relative, line,
                                        "every allow and expect carries reason = \"...\""))
            if any(lint == "dead_code" or lint.endswith("::dead_code") for lint in lints):
                findings.append(Finding("dead_code_suppression", relative, line,
                                        "gate the item for the configurations that use it"))
        if not is_test_path(path):
            if relative.startswith("src/") and not relative.startswith(f"{ARCH_DIRECTORY}/"):
                for line, code in enumerate(clean_rust_code(text, scrub_attributes=False).split("\n"), 1):
                    if TARGET_FEATURE_RE.search(code) or CPU_DETECT_RE.search(code):
                        findings.append(Finding("architecture_selection_outside_shared", relative, line,
                                                "run-time CPU detection and target_feature belong in shared/"))
            cleaned = clean_rust_code(text)
            for match in PLACEHOLDER_RE.finditer(cleaned):
                findings.append(Finding("placeholder_in_production", relative,
                                        cleaned.count("\n", 0, match.start()) + 1,
                                        "unproved functions return NaN; no placeholder branches"))
    return findings


def sizes() -> list[SizeReview]:
    """Production Rust files above the cohesion target, largest first.

    Generated constant tables under `tables/` contain only static data arrays
    (no logic to split for cohesion) and are excluded alongside tests.
    """
    reviews = []
    for path in rust_source_paths():
        if is_test_path(path) or "tables" in path.parts:
            continue
        lines = len(path.read_text(encoding="utf-8").splitlines())
        if lines > COHESION_LIMIT:
            relative = path.relative_to(ROOT).as_posix()
            reviews.append(SizeReview(relative, lines, SIZE_EXEMPT.get(relative, "")))
    return sorted(reviews, key=lambda review: -review.lines)


def stale_size_exemptions(reviews: list[SizeReview]) -> list[Finding]:
    """The exemptions of files that are gone or now fit the target."""
    oversized = {review.path for review in reviews}
    return [Finding("stale_size_exemption", path, 1,
                    "the file is gone or is within the target; remove the exemption")
            for path in sorted(SIZE_EXEMPT) if path not in oversized]


def python_findings() -> list[Finding]:
    """Syntax, facade purity, explicit imports, and test separation of `tools/`."""
    findings = []
    tree = ROOT / "tools"
    for path in sorted(tree.rglob("*.py")):
        relative = path.relative_to(ROOT)
        if EXCLUDED_TOOL_DIRECTORIES.intersection(relative.parts):
            continue
        name = relative.as_posix()
        text = path.read_text(encoding="utf-8")
        try:
            module = ast.parse(text, filename=name)
        except SyntaxError as error:
            findings.append(Finding("invalid_python_source", name, error.lineno or 1, error.msg))
            continue
        if path.name == "__init__.py" and "tests" not in relative.parts:
            for node in module.body:
                documented = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                exported = (isinstance(node, ast.Assign)
                            and all(isinstance(target, ast.Name) and target.id == "__all__"
                                    for target in node.targets))
                if not (documented or exported or isinstance(node, (ast.Import, ast.ImportFrom))):
                    findings.append(Finding("implementation_in_python_facade", name, node.lineno,
                                            "__init__.py holds only documentation, imports, and __all__"))
        for node in ast.walk(module):
            if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
                findings.append(Finding("python_wildcard_import", name, node.lineno,
                                        "import the names explicitly"))
            if "tests" in relative.parts:
                continue
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                findings.append(Finding("python_test_in_production", name, node.lineno,
                                        "tests belong under tests/"))
    return findings
