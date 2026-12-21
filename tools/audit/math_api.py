"""The `Numeric` trait against its inherent forwarders and `docs/API.md`.

`Numeric` is the single function contract. The audit compares written
declarations, without expanding macros: the method lists of the forwarding
macro, with the arity of each group, and the method table of the API
documentation. Cargo checks the trait implementations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .common import Finding, ROOT
from .rust_source import clean_rust_code, split_top_level, top_level_items

NUMERIC = "src/traits/numeric.rs"
FORWARDERS = "src/types/api/methods.rs"
API_DOCUMENTATION = "docs/API.md"
# Parameters and result of each forwarder group in the inherent macro.
FORWARDER_SIGNATURES = {
    "unary": (("&self",), "Self"),
    "binary": (("&self", "&Self"), "Self"),
    "pair": (("&self",), "(Self,Self)"),
    "ternary": (("&self", "&Self", "&Self"), "Self"),
}


@dataclass(frozen=True)
class Method:
    """A trait method: its name, line, parameter types, and result type."""

    name: str
    line: int
    parameters: tuple[str, ...]
    result: str

    def signature(self) -> tuple[tuple[str, ...], str]:
        """The parameter and result types without whitespace."""
        return (tuple(re.sub(r"\s+", "", value) for value in self.parameters),
                re.sub(r"\s+", "", self.result))


def declared_methods(text: str, name: str) -> list[Method]:
    """Read the members of trait `name`."""
    cleaned = clean_rust_code(text)
    methods = []
    found = False
    for item in top_level_items(text):
        if item.kind != "trait" or item.name != name:
            continue
        found = True
        opening = cleaned.index("{", item.start)
        body = text[opening + 1:item.end - 1]
        for member in top_level_items(body):
            if member.kind != "fn":
                continue
            match = re.fullmatch(r"(?:pub\s+)?(?:const\s+)?fn\s+(\w+)\s*\((.*)\)\s*->\s*(.+)",
                                 member.header, re.DOTALL)
            if not match:
                # A method without a result type matches no forwarder group.
                parameters, result = (), ""
            else:
                parameters = tuple(parameter if parameter.strip() == "&self"
                                   else parameter.split(":", 1)[-1].strip()
                                   for parameter in split_top_level(without_generics(match[2])))
                result = match[3].strip()
            methods.append(Method(member.name, text.count("\n", 0, opening + 1 + member.start) + 1,
                                  parameters, result))
    if not found:
        raise ValueError(f"missing trait {name}")
    return methods


def without_generics(text: str) -> str:
    """Drop generic arguments, whose commas do not separate parameters."""
    while re.search(r"<[^<>]*>", text):
        text = re.sub(r"<[^<>]*>", "", text)
    return text


def forwarder_groups(text: str) -> dict[str, list[str]]:
    """Method names listed in each `numeric_methods!(@group ...)` invocation."""
    groups = {}
    for group, names in re.findall(r"numeric_methods!\(@(\w+)\s+([^)]*)\)", clean_rust_code(text)):
        groups.setdefault(group, []).extend(names.split())
    explicit = re.findall(r"pub fn (\w+)\(value: &Number\)", text)
    groups.setdefault("explicit", []).extend(explicit)
    return groups


def mathematical_api_findings(sources: dict[str, str]) -> list[Finding]:
    """Compare the written `Numeric` surfaces without expanding macros."""
    findings = []

    def add(kind: str, path: str, detail: str, line: int = 1) -> None:
        findings.append(Finding(kind, path, line, detail))

    def read(name: str, path: str) -> dict[str, Method]:
        try:
            methods = declared_methods(sources[path], name)
        except (KeyError, ValueError) as error:
            add("unparsed_math_api", path, str(error))
            return {}
        result = {}
        for method in methods:
            if method.name in result:
                add("duplicate_math_method", path, method.name, method.line)
            result[method.name] = method
        return result

    numeric = read("Numeric", NUMERIC)

    groups = forwarder_groups(sources.get(FORWARDERS, ""))
    forwarded = {}
    for group, names in groups.items():
        for name in names:
            if name in forwarded:
                add("duplicate_math_method", FORWARDERS, name)
            forwarded[name] = group
    cleaned_forwarders = clean_rust_code(sources.get(FORWARDERS, ""))
    for target in ("Real", "Number", "Complex"):
        if not re.search(rf"numeric_methods!\([^)]*\b{target}\b", cleaned_forwarders):
            add("missing_numeric_methods_invocation", FORWARDERS,
                f"numeric_methods! is not invoked for {target}")
    for method in sorted(set(numeric) - set(forwarded)):
        add("inherent_numeric_coverage", FORWARDERS, f"missing forwarder for Numeric::{method}")
    for method in sorted(set(forwarded) - set(numeric)):
        add("inherent_numeric_coverage", FORWARDERS, f"forwarder {method} has no Numeric contract")
    for method, group in sorted(forwarded.items()):
        if method in numeric and group in FORWARDER_SIGNATURES \
                and numeric[method].signature() != FORWARDER_SIGNATURES[group]:
            add("inherent_numeric_signature", FORWARDERS,
                f"{method} is listed as {group} but Numeric declares another signature")

    documentation = sources.get(API_DOCUMENTATION, "")
    section = documentation.partition("## `Numeric`")[2].split("\n## ", 1)[0]
    documented = {method for row in section.splitlines() if row.startswith("|")
                  for method in re.findall(r"`(\w+)`", row)}
    for method in sorted(set(numeric) - documented):
        add("numeric_documentation_coverage", API_DOCUMENTATION, f"missing Numeric::{method} in the method table")
    for method in sorted(documented - set(numeric)):
        add("numeric_documentation_coverage", API_DOCUMENTATION, f"documented method {method} is absent from Numeric")
    return findings


def findings() -> list[Finding]:
    """The API findings of the trait, forwarder, and documentation files."""
    sources = {}
    result = []
    for path in (NUMERIC, FORWARDERS, API_DOCUMENTATION):
        if (ROOT / path).is_file():
            sources[path] = (ROOT / path).read_text(encoding="utf-8")
        else:
            result.append(Finding("missing_math_api_source", path, 1, "the file does not exist"))
    return result + mathematical_api_findings(sources)
