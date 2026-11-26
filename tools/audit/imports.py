"""Rust imports: groups and their order, duplicates, wildcards, aliases,
facade boundaries between modules and subsystems, and inline qualified paths
outside macros."""

from __future__ import annotations

import re
from pathlib import Path

from .common import Finding, ROOT, crate_root_module, is_test_path, rust_source_paths
from .import_parser import (
    ALIAS_IMPORTS,
    CODE_ITEM_RE,
    EXTERNAL_CRATE_ROOTS,
    IMPORT_GROUPS,
    INLINE_MOD_RE,
    MODULE_DECL_RE,
    boundary_for_module,
    count_alias_usage,
    expand_use_tree,
    import_groups,
    import_sort_key,
    import_target_group,
    is_test_module_name,
    module_name,
    project_import_violation,
    qualified_path_matches,
    resolve_relative_path,
    staircase_boundaries,
)
from .rust_source import clean_rust_code, top_level_items


def findings() -> list[Finding]:
    """The import findings of every Rust source."""
    boundaries = staircase_boundaries()
    keys = set()
    for path in rust_source_paths():
        analyzer = FileAnalyzer(path, boundaries)
        analyzer.analyze()
        keys.update(analyzer.finding_keys)
    return [Finding(*key) for key in sorted(keys)]


class FileAnalyzer:
    """The import findings of one Rust file: header imports and their order,
    then a line scan for nested imports and inline qualified paths."""

    def __init__(self, path: Path, boundaries: set[str]) -> None:
        self.path = path
        self.rel_path = path.relative_to(ROOT).as_posix()
        self.boundaries = boundaries
        self.raw_text = path.read_text(encoding="utf-8")
        self.raw_lines = self.raw_text.splitlines()
        self.lines = clean_rust_code(self.raw_text, scrub_attributes=False).splitlines()
        self.code_lines = clean_rust_code(self.raw_text, scrub_attributes=True).splitlines()
        self.base_module = module_name(path)
        self.crate_root = crate_root_module(path)
        self.test_file = is_test_path(path)
        self.local_modules = {
            m.group(1)
            for m in re.finditer(MODULE_DECL_RE.pattern, clean_rust_code(self.raw_text), re.MULTILINE)
            if not is_test_module_name(m.group(1))
        }

        self.finding_keys: set[tuple[str, str, int, str]] = set()
        self.private_imports: list[tuple[int, int, str, int]] = []
        self.public_imports: list[tuple[int, int, str]] = []
        self.module_declaration_lines: list[int] = []

        self.in_use_stmt = False
        self.use_stmt_lines: list[str] = []
        self.use_start_lineno = 0
        self.brace_depths = {"{": 0, "(": 0, "[": 0}
        self.nested_modules: list[tuple[str, int]] = []
        self.seen_code = False
        self.macro_body_depth: int | None = None
        self.macro_open_char: str | None = None

    def analyze(self) -> None:
        parent = self.path.parent / "mod.rs"
        parent_text = parent.read_text(encoding="utf-8") if parent.is_file() and parent != self.path else None
        for finding in use_tree_findings(self.raw_text, self.rel_path, None if self.test_file else parent_text):
            self.finding_keys.add((finding.kind, finding.path, finding.line, finding.detail))
        self._collect_header_imports()
        for lineno, line in enumerate(self.lines, start=1):
            self._handle_line(line, lineno)
        self._check_import_order()
        self._check_reexport_order()
        if self.in_use_stmt:
            self.finding_keys.add(("unterminated_import", self.rel_path, self.use_start_lineno, "use declaration has no terminating semicolon"))

    def _collect_header_imports(self) -> None:
        """Read complete module items before scanning nested code and macros.

        Mask only the recorded declarations, preserving offsets and newlines.
        Their use-tree braces must not alter the execution-scope counters.
        """
        try:
            items = top_level_items(self.raw_text)
        except ValueError:
            # use_tree_findings has already reported the parse failure.
            return
        masked = list("\n".join(self.lines))
        masked_code = list("\n".join(self.code_lines))
        header_closed = False
        for item in items:
            line = self.raw_text.count("\n", 0, item.start) + 1
            if item.kind == "mod" and not is_test_module_name(item.name):
                self.module_declaration_lines.append(line)
            if item.kind != "use":
                if item.kind not in {"mod", "extern crate"}:
                    header_closed = True
                continue
            end_line = self.raw_text.count("\n", 0, item.end) + 1
            public = bool(re.match(r"pub\b", item.header))
            declaration = re.sub(r"^(?:pub\s*(?:\([^)]*\))?\s+)?use\s+", "", item.header)
            declaration = re.sub(r"\s*::\s*", "::", declaration)
            declaration = re.sub(r"\s+", " ", declaration).strip()
            if public:
                self.public_imports.append((line, end_line, declaration))
            else:
                self._record_private_import(line, end_line, declaration)
                if header_closed and not self.test_file:
                    self.finding_keys.add(("use_not_at_top", self.rel_path, line,
                                           "import declaration follows non-header item; imports must reside in module header"))
            self._handle_use_statement(declaration, self.base_module,
                                       boundary_for_module(self.base_module, self.boundaries),
                                       line, end_line, public)
            for offset in range(item.start, item.end):
                if offset < len(masked) and masked[offset] != "\n":
                    masked[offset] = " "
                    masked_code[offset] = " "
        self.lines = "".join(masked).splitlines()
        self.code_lines = "".join(masked_code).splitlines()

    def _record_private_import(self, line: int, end_line: int, declaration: str) -> None:
        groups = import_groups(declaration)
        if len(groups) > 1:
            names = ", ".join(IMPORT_GROUPS[group] for group in sorted(groups))
            self.finding_keys.add(("mixed_import_groups", self.rel_path, line,
                                   f"use tree conflates distinct import groups ({names}); imports from separate groups require independent declarations"))
        self.private_imports.append((line, end_line, declaration,
                                     min(groups, default=import_target_group(declaration))))

    def _handle_line(self, line: str, lineno: int) -> None:
        is_use_line = False
        if not self.in_use_stmt:
            m = re.match(r"^\s*(?:pub(?:\([^)]+\))?\s+)?use\s+(.*)", line)
            if m:
                is_use_line = True
                self.in_use_stmt = True
                self.use_start_lineno = lineno
                self.use_stmt_lines = [m.group(1)]
                if ";" in line:
                    self.in_use_stmt = False
                    self._process_collected_use_stmt(lineno)
        else:
            is_use_line = True
            self.use_stmt_lines.append(line)
            if ";" in line:
                self.in_use_stmt = False
                self._process_collected_use_stmt(lineno)

        mod_match = INLINE_MOD_RE.match(line)
        if mod_match:
            next_depth = self.brace_depths["{"] + line.count("{") - line.count("}")
            if next_depth > self.brace_depths["{"]:
                self.nested_modules.append((mod_match.group(1), next_depth))

        mr_match = re.search(r"\bmacro_rules!\s+([A-Za-z_][A-Za-z0-9_]*)\s*([{\[(])", line)
        if self.macro_body_depth is None and mr_match:
            self.macro_open_char = mr_match.group(2)
            self.macro_body_depth = self.brace_depths[self.macro_open_char]

        inside_macro = (self.macro_body_depth is not None and self.macro_open_char and self.brace_depths[self.macro_open_char] > self.macro_body_depth)
        inside_test_module = any(is_test_module_name(name) for name, _depth in self.nested_modules)
        module_declaration = MODULE_DECL_RE.match(line)
        is_mod_line = module_declaration is not None
        if (
            module_declaration is not None
            and not is_test_module_name(module_declaration.group(1))
            and self.brace_depths["{"] == 0
        ):
            self.module_declaration_lines.append(lineno)

        is_pub_use = bool(re.match(r"^\s*pub(?:\([^)]+\))?\s+use\b", line))
        if is_use_line and not is_pub_use and self.seen_code and not self.test_file and not inside_test_module and not inside_macro and not self.nested_modules:
            self.finding_keys.add(("use_not_at_top", self.rel_path, lineno, "import declaration follows non-header item; imports must reside in module header"))

        code_line = self.code_lines[lineno - 1] if lineno - 1 < len(self.code_lines) else ""
        if not is_use_line and not inside_test_module and not is_mod_line and not mr_match:
            stripped = code_line.strip()
            if self.brace_depths["{"] == 0 and CODE_ITEM_RE.match(code_line):
                self.seen_code = True
            is_ignored_prefix = stripped.startswith("pub(in ") or stripped.startswith("macro_rules!")
            if not is_ignored_prefix:
                self._handle_code_line(code_line, lineno, inside_macro)

        # Use-tree braces are import syntax, not module or execution scope.
        if not is_use_line:
            self._update_braces(line)

    def _check_import_order(self) -> None:
        previous: tuple[int, int, str, int] | None = None
        for current in self.private_imports:
            line, _end_line, source, group = current
            if previous is not None:
                _previous_line, previous_end, previous_source, previous_group = previous
                if group < previous_group:
                    self.finding_keys.add(
                        ("import_group_order", self.rel_path, line,
                         f"{source} must precede {previous_source}; expected group order: core/std -> alloc -> external crates -> crate:: -> super:: -> self::/child")
                    )
                elif (group == previous_group and "{" not in source and "{" not in previous_source
                      and import_sort_key(source) < import_sort_key(previous_source)):
                    self.finding_keys.add(
                        ("import_path_order", self.rel_path, line, f"{source} must sort before {previous_source}")
                    )

                between = self.raw_lines[previous_end: line - 1]
                blank_lines = sum(not item.strip() for item in between)
                expected_blanks = 1 if group != previous_group else 0
                if blank_lines != expected_blanks:
                    self.finding_keys.add(
                        ("import_group_spacing", self.rel_path, line,
                         f"{IMPORT_GROUPS[group]} import follows {IMPORT_GROUPS[previous_group]} with {blank_lines} blank line(s); expected {expected_blanks}")
                    )
            previous = current

    def _check_reexport_order(self) -> None:
        if self.path.name not in {"mod.rs", "lib.rs"} or not self.public_imports:
            return

        last_module_line = max(self.module_declaration_lines, default=0)
        for line, _end_line, source in self.public_imports:
            if line < last_module_line:
                self.finding_keys.add(
                    ("reexport_before_module_declarations", self.rel_path, line, f"{source} must follow all module declarations")
                )

        previous_source: str | None = None
        for line, _end_line, source in self.public_imports:
            if (previous_source is not None and "{" not in source and "{" not in previous_source
                and import_sort_key(source.split("::", 1)[0]) < import_sort_key(previous_source.split("::", 1)[0])):
                self.finding_keys.add(
                    ("reexport_path_order", self.rel_path, line, f"{source} must sort before {previous_source}")
                )
            previous_source = source

        first_reexport_line = self.public_imports[0][0]
        for line, _end_line, source, _group in self.private_imports:
            if line > first_reexport_line:
                self.finding_keys.add(
                    ("private_import_after_reexport", self.rel_path, line, f"{source} must precede module declarations and facade re-exports in mod.rs")
                )

    def _process_collected_use_stmt(self, end_lineno: int) -> None:
        full_use = " ".join(self.use_stmt_lines).split(";", 1)[0].strip()
        self.use_stmt_lines = []
        source_parts = self.base_module.split("::") + [name for name, _depth in self.nested_modules]
        if source_parts == [""]:
            source_parts = []
        source_mod = "::".join(source_parts)
        source_boundary = boundary_for_module(source_mod, self.boundaries)
        inside_test_module = any(is_test_module_name(name) for name, _depth in self.nested_modules)

        is_pub_use = bool(re.match(r"^\s*pub(?:\([^)]+\))?\s+use\b", self.lines[self.use_start_lineno - 1]))
        if not self.nested_modules and self.brace_depths["{"] == 0 and self.macro_body_depth is None:
            if is_pub_use:
                self.public_imports.append((self.use_start_lineno, end_lineno, full_use))
            else:
                self._record_private_import(self.use_start_lineno, end_lineno, full_use)
        if inside_test_module:
            return
        self._handle_use_statement(full_use, source_mod, source_boundary, self.use_start_lineno, end_lineno, is_pub_use)

    def _handle_use_statement(
        self,
        raw_use: str,
        source_mod: str,
        source_boundary: str | None,
        lineno: int,
        end_lineno: int,
        is_pub_use: bool,
    ) -> None:
        for raw_target, alias in expand_use_tree(raw_use):
            # A macro repetition such as `$($name),*` is not a glob import.
            if (not self.test_file and "$" not in raw_use
                    and (raw_target == "*" or raw_target.endswith("::*"))):
                self.finding_keys.add(("wildcard_import", self.rel_path, lineno, "import explicit names so subsystem dependencies remain visible"))
            normalized = resolve_relative_path(source_mod, raw_target, self.crate_root)
            if (alias and alias != "_" and not is_pub_use and (alias, normalized) not in ALIAS_IMPORTS
                    and count_alias_usage(self.lines, alias, end_lineno) == 0):
                self.finding_keys.add(("unused_alias_import", self.rel_path, lineno, f"{alias} -> {normalized}"))

            if self.test_file:
                # Tests may inspect implementation modules. Their top-level
                # imports still obey grouping, ordering and duplicate checks.
                continue

            if raw_target.startswith("super::super"):
                self.finding_keys.add(("deep_relative_import", self.rel_path, lineno, raw_target))

            import_violation = project_import_violation(
                raw_target, source_path=self.rel_path, source_mod=source_mod,
                plumbing_file=self.path.name in {"mod.rs", "lib.rs"},
                local_modules=self.local_modules,
            )
            if import_violation is not None:
                self.finding_keys.add((import_violation, self.rel_path, lineno, raw_target))

            if raw_target.startswith("crate::"):
                if source_boundary is not None:
                    target_boundary = boundary_for_module(normalized, self.boundaries)
                    if target_boundary == source_boundary:
                        self.finding_keys.add(("self_referential_crate_import", self.rel_path, lineno, f"{raw_target}: subsystem-internal import must use relative path (super::)"))

            if raw_target.startswith("crate::") and "::" not in raw_target[7:]:
                self.finding_keys.add(("crate_root_import", self.rel_path, lineno, raw_target))

            if "::logic::" in normalized and normalized.startswith("src::"):
                logic_boundary = normalized.split("::logic::", 1)[0]
                if source_boundary != logic_boundary:
                    self.finding_keys.add(("cross_boundary_logic_import", self.rel_path, lineno, f"{source_mod} -> {normalized}"))
                elif not (source_mod == logic_boundary or "::api" in source_mod
                          or source_mod.startswith(f"{logic_boundary}::logic")):
                    after_logic = normalized.split("::logic::", 1)[1]
                    if "::" in after_logic:
                        self.finding_keys.add(("deep_logic_surface_bypass", self.rel_path, lineno, f"{source_mod} -> {normalized}"))
                    else:
                        self.finding_keys.add(("logic_surface_import", self.rel_path, lineno, f"{source_mod} -> {normalized}"))

    def _handle_code_line(self, line: str, lineno: int, inside_macro: bool) -> None:
        if self.test_file or inside_macro:
            # Macro expansion and name resolution remain Cargo's responsibility.
            return
        for match in qualified_path_matches(line):
            self.finding_keys.add(("inline_qualified_path", self.rel_path, lineno, match))

    def _update_braces(self, line: str) -> None:
        self.brace_depths["{"] += line.count("{") - line.count("}")
        self.brace_depths["("] += line.count("(") - line.count(")")
        self.brace_depths["["] += line.count("[") - line.count("]")
        if self.macro_body_depth is not None and self.macro_open_char and self.brace_depths[self.macro_open_char] <= self.macro_body_depth:
            self.macro_body_depth = None
            self.macro_open_char = None
        while self.nested_modules and self.brace_depths["{"] < self.nested_modules[-1][1]:
            self.nested_modules.pop()


def use_tree_findings(text: str, path: str, parent_text: str | None) -> list[Finding]:
    """Duplicates within and across use trees, imports that bypass the parent
    registry (`parent_text`), the order of grouped imports, and several
    imports on one line."""
    result = []

    def add(kind: str, offset: int, detail: str) -> None:
        result.append(Finding(kind, path, text.count("\n", 0, offset) + 1, detail))
    try:
        items = top_level_items(text)
    except ValueError as error:
        add("unparsed_import_structure", 0, str(error))
        return result
    private_sibling_names = set()
    sibling_modules = set()
    if parent_text:
        try:
            parent_items = top_level_items(parent_text)
        except ValueError as error:
            add("unparsed_parent_import_structure", 0, str(error))
            parent_items = []
        for parent_item in parent_items:
            if parent_item.kind == "mod":
                sibling_modules.add(parent_item.name)
            if parent_item.kind == "use" and re.match(r"use\s+", parent_item.header):
                declaration = re.sub(r"^use\s+", "", parent_item.header)
                for target, alias in expand_use_tree(declaration):
                    root = target.split("::", 1)[0]
                    if root not in EXTERNAL_CRATE_ROOTS | {"super", "crate"}:
                        private_sibling_names.add(alias or target.split("::")[-1])
    seen = set()
    previous = None
    for item in items:
        if item.kind != "use":
            continue
        declaration = re.sub(r"^(?:pub\s*(?:\([^)]*\))?\s+)?use\s+", "", item.header)
        entries = expand_use_tree(declaration)
        public = bool(re.match(r"pub\b", item.header))
        # Identical imports under different cfg predicates are valid. Duplicate
        # entries within a single use tree are never required by target selection.
        local_seen = set()
        for target, alias in entries:
            identity = (target, alias)
            if identity in local_seen:
                add("duplicate_import_in_tree", item.start, target)
            local_seen.add(identity)
            if target.startswith("super::") and target.count("::") == 1 and target[7:] in private_sibling_names:
                add("private_sibling_prelude", item.start, f"{target} is privately imported from a sibling by mod.rs; reexport the item explicitly")
            parts = target.split("::")
            if not public and len(parts) > 2 and parts[0] == "super" and parts[1] in sibling_modules:
                add("direct_sibling_import", item.start, f"{target} bypasses the parent facade; reexport the item in mod.rs and import super::Thing")
        # Literal values distinguish target/feature branches. The masked code
        # deliberately erases those values and cannot be used as their identity.
        cfg = tuple(attribute.raw.strip() for attribute in item.attributes
                    if re.match(r"cfg(?:_attr)?\s*\(", attribute.code))
        for target, alias in entries:
            identity = (target, alias, cfg, public)
            if identity in seen:
                add("duplicate_import", item.start, target)
            seen.add(identity)
        # Do not let grouped use trees bypass sorting between declarations.
        # cfg-gated alternatives retain their source order when roots coincide.
        # rustfmt puts a single-path declaration before a grouped declaration
        # of the same parent. Compare the declared group prefixes, not their
        # first leaves: `use super::Z; use super::{A, B};` is valid formatting.
        prefix = declaration.split("{", 1)[0].rstrip(":").strip()
        group_root = prefix.split("::", 1)[0]
        if previous is not None:
            old_root, old_prefix, old_public = previous
            same_branch = prefix.startswith(old_prefix + "::") or old_prefix.startswith(prefix + "::")
            if public == old_public and group_root == old_root and prefix != old_prefix and not same_branch:
                if import_sort_key(prefix) < import_sort_key(old_prefix):
                    add("grouped_import_path_order", item.start, f"{prefix} must precede {old_prefix}")
        previous = (group_root, prefix, public)
    cleaned = clean_rust_code(text)
    for match in re.finditer(r";[^\n]*\buse\s+", cleaned):
        add("multiple_imports_on_line", match.start(), "each import declaration occupies its own source line")
    return result
