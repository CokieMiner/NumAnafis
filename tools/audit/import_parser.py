"""Rust use trees, import groups and order, module paths, and the import rules
that depend on the module hierarchy."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from .common import CRATES, ROOT, crate_root_module
from .rust_source import split_top_level

INLINE_MOD_RE = re.compile(r"^\s*(?:pub(?:\([^)]+\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{")
MODULE_DECL_RE = re.compile(r"^\s*(?:pub(?:\([^)]+\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\{|;)")
QUALIFIED_PATH_RE = re.compile(r"((?:\$crate|[A-Za-z_][A-Za-z0-9_]*)(?:::[A-Za-z_][A-Za-z0-9_]*)+)")
CODE_ITEM_RE = re.compile(r"^\s*(?:pub(?:\([^)]+\))?\s+)?(?:const|static|fn|struct|enum|trait|impl|type)\b")
IMPORT_GROUPS = ("standard", "alloc", "external", "crate", "super", "local")
# Aliases that need no use beyond their import, as (alias, target).
ALIAS_IMPORTS = {("FmtResult", "core::fmt::Result")}
# Two-segment paths allowed inline in code.
INLINE_PATHS = {"alloc::vec", "array::from_fn"}
PRIMITIVE_TYPES = {"f32", "f64", "i8", "i16", "i32", "i64", "i128", "isize",
                   "u8", "u16", "u32", "u64", "u128", "usize", "str", "bool", "char"}


def cargo_dependency_roots() -> set[str]:
    """The dependencies of every audited crate, and the library under its own name."""
    names = set()
    for crate in CRATES:
        manifest = crate.path / "Cargo.toml"
        if not manifest.is_file():
            continue
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        for table in (data, *data.get("target", {}).values()):
            for kind in ("dependencies", "dev-dependencies", "build-dependencies"):
                names.update(table.get(kind, {}).keys())
        if not crate.directory:
            names.add(data.get("lib", {}).get("name", data["package"]["name"]))
    return {name.replace("-", "_") for name in names}


EXTERNAL_CRATE_ROOTS = {"core", "std", "alloc"} | cargo_dependency_roots()


def is_test_module_name(name: str) -> bool:
    return name == "tests" or name.endswith("_tests")


def parse_alias(path: str) -> tuple[str, str | None]:
    """The target of `path` and its alias after `as`, if any."""
    parts = re.split(r"\s+as\s+", path, maxsplit=1)
    return parts[0].strip(), parts[1].strip() if len(parts) == 2 else None


def expand_use_tree(tree: str) -> list[tuple[str, str | None]]:
    """Every (path, alias) pair of a use tree, with nested groups expanded."""
    tree = re.sub(r"\s*::\s*", "::", tree.strip())
    if tree.startswith("{") and tree.endswith("}"):
        return [path for item in split_top_level(tree[1:-1]) for path in expand_use_tree(item)]
    depth = 0
    group_start = -1
    for index, char in enumerate(tree):
        if char == "{":
            if depth == 0:
                group_start = index
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and group_start != -1:
                prefix = tree[:group_start - 2].strip()
                suffix = tree[index + 1:].strip().removeprefix("::")
                paths = []
                for item in split_top_level(tree[group_start + 1:index]):
                    for part, alias in expand_use_tree(item):
                        combined = prefix if part == "self" else f"{prefix}::{part}"
                        paths.append((f"{combined}::{suffix}" if suffix else combined, alias))
                return paths
    return [parse_alias(tree)]


def import_target_group(raw_target: str) -> int:
    """The index in `IMPORT_GROUPS` of the group of an import path."""
    root = raw_target.lstrip(":").strip().split("::", 1)[0].split("{", 1)[0].strip()
    if root in {"core", "std"}:
        return 0
    if root == "alloc":
        return 1
    if root in EXTERNAL_CRATE_ROOTS:
        return 2
    if root == "crate":
        return 3
    if root == "super":
        return 4
    return 5


def import_groups(raw_use: str) -> set[int]:
    return {import_target_group(target) for target, _alias in expand_use_tree(raw_use)}


def import_sort_key(source: str) -> tuple[tuple[int, str | int], ...]:
    """The rustfmt order of import paths: the roots `self`, `super`, and
    `crate` first, then natural order with numbers compared by value."""
    source = parse_alias(source)[0]
    root_rank = {"self": -3, "super": -2, "crate": -1}.get(source.split("::", 1)[0], 0)
    natural = tuple((1, int(part)) if part.isdigit() else (0, part)
                    for part in re.split(r"(\d+)", source) if part)
    return ((0, root_rank),) + natural


def resolve_relative_path(source: str, target: str, crate_root: str = "src") -> str:
    """The module path, from the repository root, of `target` imported in
    module `source`."""
    target = parse_alias(target)[0]
    if target == "self":
        return source
    if target == "super":
        return "::".join(source.split("::")[:-1])
    if target.startswith("crate::"):
        return f"{crate_root}::{target[7:]}"
    if target.startswith("self::"):
        return f"{source}::{target[6:]}"
    if target.startswith("super::"):
        parts = source.split("::")
        rest = target
        while rest.startswith("super::"):
            rest = rest[7:]
            if len(parts) > 1:
                parts.pop()
        if rest:
            parts.extend(rest.split("::"))
        return "::".join(parts)
    if target.lstrip(":").split("::", maxsplit=1)[0] not in EXTERNAL_CRATE_ROOTS:
        return f"{source}::{target}"
    return target


def boundary_for_module(module: str, boundaries: set[str]) -> str | None:
    """The deepest boundary that contains `module`."""
    candidates = [boundary for boundary in boundaries if module == boundary or module.startswith(f"{boundary}::")]
    return max(candidates, key=lambda boundary: boundary.count("::")) if candidates else None


def project_import_violation(raw_target: str, *, source_path: str, source_mod: str, plumbing_file: bool,
                             local_modules: set[str]) -> str | None:
    """The kind of rule an import of the project breaks, if any: a crate path
    deeper than `crate::subsystem::Item` or within the same subsystem, or a
    path that bypasses the parent facade. Registries (`plumbing_file`) may
    import from their child modules."""
    parts = [part for part in parse_alias(raw_target)[0].split("::") if part]
    if not parts or parts[0] in EXTERNAL_CRATE_ROOTS:
        return None
    if parts[0] == "crate":
        if len(parts) != 3:
            return "deep_project_import"
        source_parts = source_mod.split("::")
        source_subsystem = source_parts[1] if len(source_parts) >= 2 and source_parts[0] == "src" else None
        if source_subsystem == parts[1]:
            return "non_parent_plumbing_import" if plumbing_file else "non_parent_implementation_import"
        return None
    if len(parts) == 2 and parts[0] in local_modules:
        return None
    if plumbing_file:
        if parts[0] == "super":
            return None if len(parts) == 2 else "non_parent_plumbing_import"
        if parts[0] == "self":
            return None if len(parts) <= 3 else "deep_project_import"
        return None if len(parts) <= 2 else "deep_project_import"
    if parts[0] == "super" and len(parts) == 2:
        return None
    if parts[0] == "super" and len(parts) == 3:
        parent = (ROOT / source_path).parent
        sibling = (parent / f"{parts[1]}.rs").is_file() or (parent / parts[1] / "mod.rs").is_file()
        if not sibling and parts[1][0].isupper():
            return None
    return "non_parent_implementation_import"


def qualified_path_matches(line: str) -> list[str]:
    """The module-qualified paths of a code line: paths through a type
    (`T::Word::ONE`, `f64::from_bits`), `INLINE_PATHS`, and paths with a
    `__` segment are allowed."""
    matches = []
    for match in QUALIFIED_PATH_RE.finditer(line):
        candidate = match.group(1).strip()
        parts = candidate.split("::")
        if all(part[0].isupper() for part in parts[:-1]):
            continue
        if len(parts) == 2:
            head = parts[0]
            if head not in ("crate", "super", "self") and (head[0].isupper() or head in PRIMITIVE_TYPES):
                continue
            if candidate in INLINE_PATHS:
                continue
        if any(segment.startswith("__") for segment in parts):
            continue
        matches.append(candidate)
    return matches


def count_alias_usage(lines: list[str], alias: str, end_line: int) -> int:
    pattern = re.compile(rf"\b{re.escape(alias)}\b")
    return sum(len(pattern.findall(line)) for line in lines[end_line:])


def module_name(path: Path) -> str:
    """The module path of a Rust file, from the repository root."""
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    crate_root = crate_root_module(path).split("::")
    if parts and (parts[-1] == "mod" or (parts[-1] in {"lib", "main"} and parts[:-1] == crate_root)):
        parts.pop()
    return "::".join(parts)


def staircase_boundaries() -> set[str]:
    """The subsystems of the library: directories of `src/` with an `api`
    module and a `logic` directory."""
    boundaries = set()
    for directory in (ROOT / "src").rglob("*"):
        if not directory.is_dir():
            continue
        has_api = (directory / "api.rs").exists() or (directory / "api" / "mod.rs").exists()
        if has_api and (directory / "logic").is_dir():
            boundaries.add("::".join(directory.relative_to(ROOT).parts))
    return boundaries
