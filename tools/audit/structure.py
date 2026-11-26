"""Rust file structure: visibility, module registries, exported functions, and
test layout."""

from __future__ import annotations

import re

from .common import Finding, ROOT, is_test_path, rust_source_paths
from .rust_source import attributes, cfg_requires_test, clean_rust_code, is_test_attribute, top_level_items

FORBIDDEN_VISIBILITY_RE = re.compile(r"\bpub\s*\(\s*(?:(?:crate|super)\s*\)|in\b[^)]*\))")
PUBLIC_MODULE_RE = re.compile(r"\bpub(?:\s*\([^)]*\))?\s+mod\b")
# Free functions that form the user's constructor shortcuts, per file.
CONSTRUCTOR_FUNCTIONS = {
    "src/types/api/constructors.rs": {"n", "r", "c", "i"},
}


def findings() -> list[Finding]:
    """The structure findings of every Rust source."""
    result = []
    for path in rust_source_paths():
        relative = path.relative_to(ROOT).as_posix()
        test_file = is_test_path(path)
        if path.name == "tests.rs" and path.with_suffix("").is_dir():
            result.append(Finding("conflicting_test_layout", relative, 1,
                                  "a module uses either tests.rs or tests/, never both"))
        registry = path.name == "mod.rs" or (not test_file and path.name == "lib.rs")
        result.extend(file_findings(path.read_text(encoding="utf-8"), relative, registry=registry,
                                    test_file=test_file))
    return result


def file_findings(text: str, path: str, *, registry: bool, test_file: bool) -> list[Finding]:
    """The structure findings of one file; `registry` for `mod.rs` and `lib.rs`."""
    result = []

    def add(kind: str, offset: int, detail: str) -> None:
        result.append(Finding(kind, path, text.count("\n", 0, offset) + 1, detail))

    cleaned = clean_rust_code(text, scrub_attributes=False)
    for match in FORBIDDEN_VISIBILITY_RE.finditer(cleaned):
        add("forbidden_visibility", match.start(), match.group(0))
    try:
        attrs = attributes(text)
        items = top_level_items(text)
    except ValueError as error:
        add("unparsed_rust_structure", 0, str(error))
        return result
    for match in PUBLIC_MODULE_RE.finditer(cleaned):
        add("public_module_declaration", match.start(),
            "module declarations use mod; facades expose items through pub use")
    for attribute in attrs:
        if not test_file and is_test_attribute(attribute.code):
            add("test_in_production_file", attribute.start,
                "test functions belong in a dedicated tests.rs or tests/ directory")
    if registry:
        stage = 0
        for item in items:
            if not test_file and item.kind == "mod" and (item.name == "tests" or item.name.endswith("_tests")):
                if not any(cfg_requires_test(attribute.code) for attribute in item.attributes):
                    add("test_module_without_test_gate", item.start, "test module must be disabled outside cfg(test)")
                current = 3
            elif item.kind == "use":
                public = bool(re.match(r"pub\b", item.header))
                current = 2 if public else 0
                if not public and path == "src/lib.rs":
                    add("private_import_in_library_facade", item.start, item.header)
                elif not public and not re.match(r"use\s+super\s*::", item.header):
                    add("non_parent_registry_import", item.start, "private registry imports come from super::")
            elif item.kind in {"mod", "extern crate"}:
                current = 1
            else:
                add("implementation_in_module_registry", item.start, item.header)
                continue
            if current < stage:
                add("module_registry_order", item.start,
                    "required order: parent imports, modules, reexports, test modules")
            stage = max(stage, current)
            if item.kind == "mod" and not text[item.start:item.end].rstrip().endswith(";"):
                add("inline_module_in_registry", item.start,
                    "module registries contain external module declarations only")
    if test_file:
        return result
    for item in items:
        requires_test = any(cfg_requires_test(attribute.code) for attribute in item.attributes)
        valid_test_module = (registry and item.kind == "mod" and item.name == "tests"
                             and item.header.strip() == "mod tests"
                             and cleaned[item.start:item.end].rstrip().endswith(";"))
        if requires_test and not valid_test_module:
            add("test_only_item_in_production", item.start,
                "the only test-only production item is the final #[cfg(test)] mod tests declaration")
        if item.kind == "fn" and re.match(r"pub\b", item.header) \
                and item.name not in CONSTRUCTOR_FUNCTIONS.get(path, set()):
            add("exported_free_function", item.start,
                "exported kernels and helpers belong to their owning type namespace; "
                "only the constructor shortcuts n, r, c, i are free functions")
        if item.kind == "mod" and item.name == "tests" and not registry:
            add("test_module_outside_registry", item.start, "declare tests only as the final item of mod.rs")
    # Test modules with any name and multiline attributes.
    for item in items:
        if item.kind == "mod" and any(cfg_requires_test(attribute.code) for attribute in item.attributes) \
                and cleaned[item.start:item.end].rstrip().endswith("}"):
            add("inline_test_module", item.start, "test implementations must be in separate files")
    return result
