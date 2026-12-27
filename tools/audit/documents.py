"""Check proof pairing and the mathematics notation of Markdown documents.

Kernels under `src/functions/logic/` keep their proof beside them:
`<kernel>.rs`, `<kernel>.md`, and `<kernel>.py` only when a computation
certifies a constant or bound. The files of `tables/` hold the certified
constants and no arithmetic; each is read by a certificate. Markdown
mathematics uses the delimiters that GitHub renders, `$...$` inline and `$$`
on its own line for display, and avoids characters that Markdown can read as
syntax before the mathematics is rendered.
"""

from __future__ import annotations

import re

from .common import Finding, ROOT, rust_source_paths

KERNELS = ROOT / "src" / "functions" / "logic"
# The certified constants of the kernels.
TABLES = KERNELS / "tables"
# Kernel files without arithmetic to prove, and the reason.
PROOF_EXEMPT = {
    "src/functions/logic/shared/dispatch.rs": "selects the multiplier at run time and performs no arithmetic",
}
PROOF_DEVELOPMENT_RE = re.compile(
    r"\b(?:samples?|sampled|sampling|measurements?|measured|regressions?|fixtures?|"
    r"benchmarks?|provenance|corpus|corpora|mpmath|sha[-_]?256|empirical|random|seeded)\b"
    r"|\bexhaustive\s+(?:enumeration|sweep|compiled|coverage)\b"
    r"|\btests?\.rs\b",
    re.IGNORECASE,
)
FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
OLD_DELIMITER_RE = re.compile(r"\\[\[\]()]")
# The doc comments of a Rust source (`///` not followed by `/`, or `//!`);
# line numbers are preserved.
DOC_COMMENT_RE = re.compile(r"^\s*//(?:/(?!/)|!)")
# Inside mathematics, Markdown may still take `*` and a `_` after a symbol as
# emphasis, and it consumes the backslash of `\` before ASCII punctuation.
MATH_HAZARDS = (
    (re.compile(r"\*"), "write \\ast for an asterisk"),
    (re.compile(r"(?<![A-Za-z0-9\\])_"), "attach a subscript to a letter, e.g. \\operatorname{RN_{53}}"),
    (re.compile(r"\\[!-/:-@\[-`{-~]"),
     "Markdown consumes a backslash before punctuation; use \\thinspace, \\lbrace, \\rbrace, \\Vert"),
)
EXCLUDED_DIRECTORIES = {"target", "__pycache__", "node_modules"}


def findings() -> list[Finding]:
    """The proof findings, the mathematics findings of every Markdown file
    outside hidden and generated directories, and the same checks on the doc
    comments of every Rust source."""
    result = proof_findings()
    result.extend(inventory_findings())
    for path in sorted(ROOT.rglob("*.md")):
        relative = path.relative_to(ROOT)
        if not any(part.startswith(".") or part in EXCLUDED_DIRECTORIES for part in relative.parts):
            result.extend(math_findings(path.read_text(encoding="utf-8"), relative.as_posix()))
    result.extend(rust_math_findings())
    return result


def comment_text(text: str) -> str:
    """The doc comments of a Rust source, with the code blanked and the line
    numbers kept."""
    lines = []
    for line in text.split("\n"):
        match = DOC_COMMENT_RE.match(line)
        lines.append(line[match.end():] if match else "")
    return "\n".join(lines)


def rust_math_findings() -> list[Finding]:
    """The mathematics of every Rust doc comment: `AGENTS.md` applies the
    Markdown rules to doc comments as well as to the proofs."""
    result = []
    for path in rust_source_paths():
        text = path.read_text(encoding="utf-8")
        if "///" not in text and "//!" not in text:
            continue
        result.extend(math_findings(comment_text(text), path.relative_to(ROOT).as_posix()))
    return result


def proof_findings() -> list[Finding]:
    """Pair every kernel with its proof, every table file with a certificate
    that reads it, and keep development material out of proofs."""
    findings = []
    certificates = [path.read_text(encoding="utf-8") for path in sorted(KERNELS.rglob("*.py"))
                    if "tests" not in path.relative_to(ROOT).parts]
    for path in sorted(KERNELS.rglob("*")):
        relative = path.relative_to(ROOT)
        rel = relative.as_posix()
        if "tests" in relative.parts or path.suffix not in {".rs", ".md", ".py"}:
            continue
        if TABLES in path.parents:
            needed = ('"tables"', *(f'"{part}"' for part in path.relative_to(TABLES).parts))
            if path.suffix != ".rs":
                findings.append(Finding("misplaced_table_document", rel, 1,
                                        "tables/ holds only Rust constants; proofs and certificates stay beside the kernels"))
            elif path.name != "mod.rs" and not any(all(token in text for token in needed) for text in certificates):
                findings.append(Finding("uncertified_table", rel, 1, "no certificate reads this table file"))
            continue
        if path.suffix == ".rs":
            if path.name != "mod.rs" and rel not in PROOF_EXEMPT and not path.with_suffix(".md").is_file():
                findings.append(Finding("missing_proof", rel, 1, f"{path.stem}.md must prove this kernel"))
            continue
        if not path.with_suffix(".rs").is_file():
            findings.append(Finding("unpaired_proof", rel, 1, f"no kernel {path.stem}.rs beside this file"))
        if path.suffix == ".py" and not path.with_suffix(".md").is_file():
            findings.append(Finding("unpaired_certificate", rel, 1, f"no proof {path.stem}.md cites this certificate"))
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".md" and not text.startswith("# "):
            findings.append(Finding("proof_title", rel, 1, "a proof opens with a level-one title"))
        findings.extend(
            Finding("development_material_in_proof", rel, text.count("\n", 0, match.start()) + 1,
                    "proofs and certificates contain only mathematics; move development material "
                    f"to the tools: {match.group(0)}")
            for match in PROOF_DEVELOPMENT_RE.finditer(text))
    for rel in sorted(PROOF_EXEMPT):
        if not (ROOT / rel).is_file():
            findings.append(Finding("stale_proof_exemption", rel, 1, "the exempt kernel no longer exists"))
    return findings


BOUNDS_ULP_ALIAS = {"*": "mul", "/": "div"}
ULP_NAME_RE = re.compile(r'name:\s*"([a-z0-9_]+)"')
ULP_MACRO_RE = re.compile(r"(?:exact|circular|tangent|reciprocal_inverse)!\(\s*([a-z0-9_]+)\s*,")


def inventory_findings() -> list[Finding]:
    """Every function with proved bounds in `docs/BOUNDS.md` has a ULP case in
    `tools/ulp/src/families/`, and every ULP case is documented in `BOUNDS.md`."""
    bounds_path = ROOT / "docs" / "BOUNDS.md"
    ulp_dir = ROOT / "tools" / "ulp" / "src" / "families"
    bounds: set[str] = set()
    for line in bounds_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("| `"):
            cells = [cell.strip() for cell in line.split("|")[1:-1]]
            if len(cells) >= 6 and (cells[1].startswith("real") or cells[1].startswith("complex")):
                for token in re.findall(r"`([^`]+)`", cells[0]):
                    bounds.add(BOUNDS_ULP_ALIAS.get(token, token))
    ulp: set[str] = set()
    for path in sorted(ulp_dir.rglob("*.rs")):
        text = path.read_text(encoding="utf-8")
        ulp.update(ULP_NAME_RE.findall(text))
        ulp.update(ULP_MACRO_RE.findall(text))
    findings = [
        Finding("missing_ulp_case", "docs/BOUNDS.md", 1,
                f"bounded function `{name}` has no case in tools/ulp/src/families/")
        for name in sorted(bounds - ulp)
    ]
    findings.extend(
        Finding("undocumented_ulp_case", "tools/ulp/src/families", 1,
                f"ULP case `{name}` is missing from docs/BOUNDS.md")
        for name in sorted(ulp - bounds)
    )
    return findings


def masked_lines(text: str) -> list[str]:
    """Lines with fenced code blanked and inline code spans replaced by spaces."""
    lines = []
    fence = None
    for line in text.split("\n"):
        marker = FENCE_RE.match(line)
        if fence is None and marker:
            fence = marker.group(1)
            lines.append("")
        elif fence is not None:
            if marker and marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence):
                fence = None
            lines.append("")
        else:
            lines.append(re.sub(r"(`+)(?:(?!\1).)+?\1", lambda match: " " * len(match.group(0)), line))
    return lines


def math_findings(text: str, path: str) -> list[Finding]:
    """Check delimiters and Markdown hazards of the mathematics in one document."""
    findings = []

    def add(kind: str, line: int, detail: str) -> None:
        findings.append(Finding(kind, path, line, detail))

    def hazards(body: str, line: int) -> None:
        for pattern, advice in MATH_HAZARDS:
            for match in pattern.finditer(body):
                add("markdown_math_hazard", line, f"{match.group(0)!r} in {body.strip()[:60]!r}: {advice}")

    for number, line in enumerate(text.split("\n"), 1):
        if FENCE_RE.match(line) and line.strip().lstrip("`~").strip() in {"math", "latex", "tex"}:
            add("fenced_math", number, "write displayed mathematics between $$ lines")
    display_start = None
    for number, line in enumerate(masked_lines(text), 1):
        if line.strip() == "$$":
            display_start = None if display_start else number
            continue
        if display_start:
            hazards(line, number)
            continue
        for match in OLD_DELIMITER_RE.finditer(line):
            add("math_delimiter", number, f"{match.group(0)}: use $...$ inline and $$ lines for display")
        if "$$" in line:
            add("math_delimiter", number, "display mathematics opens and closes with $$ on its own line")
            continue
        dollars = [match.start() for match in re.finditer(r"(?<!\\)\$", line)]
        if len(dollars) % 2:
            add("unbalanced_math", number, "inline mathematics opens and closes on one line")
            continue
        for opening, closing in zip(dollars[::2], dollars[1::2]):
            body = line[opening + 1:closing]
            if body != body.strip():
                add("math_delimiter", number, f"no space inside the delimiters of ${body}$")
            if line.lstrip().startswith("|") and "|" in body:
                add("markdown_math_hazard", number, f"'|' in a table cell: use \\vert in ${body}$")
            hazards(body, number)
    if display_start:
        add("unbalanced_math", display_start, "display mathematics has no closing $$ line")
    return findings
