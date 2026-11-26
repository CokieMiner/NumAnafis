"""A position-preserving Rust source scanner shared by the audits.

`clean_rust_code` masks comments, and optionally literals and attributes,
without moving offsets; the item reader finds outer attributes and top-level
items in the masked text, across every cfg branch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def is_char_literal_start(text: str, offset: int) -> bool:
    """Distinguish Rust character literals from lifetimes and labels."""
    value_offset = offset + 1
    if value_offset >= len(text):
        return False
    if text[value_offset] == "\\":
        return True
    return value_offset + 1 < len(text) and text[value_offset + 1] == "'"


def clean_rust_code(text: str, *, scrub_attributes: bool = True) -> str:
    """`text` with comments and literals, and attributes with
    `scrub_attributes`, replaced by spaces; newlines and offsets are kept."""
    result: list[str] = []
    offset = 0
    state = "code"
    block_depth = 0
    raw_hashes = 0

    while offset < len(text):
        if state == "code":
            if text.startswith("//", offset):
                state = "line_comment"
                result.extend("  ")
                offset += 2
            elif text.startswith("/*", offset):
                state = "block_comment"
                block_depth = 1
                result.extend("  ")
                offset += 2
            elif text[offset] == "r":
                cursor = offset + 1
                while cursor < len(text) and text[cursor] == "#":
                    cursor += 1
                if cursor < len(text) and text[cursor] == '"':
                    state = "raw_string"
                    raw_hashes = cursor - offset - 1
                    result.extend(" " * (cursor - offset + 1))
                    offset = cursor + 1
                else:
                    result.append(text[offset])
                    offset += 1
            elif text[offset] == '"':
                state = "string"
                result.append(" ")
                offset += 1
            elif text[offset] == "'" and is_char_literal_start(text, offset):
                state = "char"
                result.append(" ")
                offset += 1
            else:
                result.append(text[offset])
                offset += 1
        elif state == "line_comment":
            char = text[offset]
            result.append("\n" if char == "\n" else " ")
            if char == "\n":
                state = "code"
            offset += 1
        elif state == "block_comment":
            if text.startswith("/*", offset):
                block_depth += 1
                result.extend("  ")
                offset += 2
            elif text.startswith("*/", offset):
                block_depth -= 1
                result.extend("  ")
                offset += 2
                if block_depth == 0:
                    state = "code"
            else:
                char = text[offset]
                result.append("\n" if char == "\n" else " ")
                offset += 1
        elif state in {"string", "char"}:
            terminator = '"' if state == "string" else "'"
            if text[offset] == "\\" and offset + 1 < len(text):
                result.extend("\n" if char == "\n" else " " for char in text[offset:offset + 2])
                offset += 2
            else:
                char = text[offset]
                result.append("\n" if char == "\n" else " ")
                offset += 1
                if char == terminator:
                    state = "code"
        else:
            terminator = '"' + "#" * raw_hashes
            if text.startswith(terminator, offset):
                result.extend(" " * len(terminator))
                offset += len(terminator)
                state = "code"
            else:
                result.append("\n" if text[offset] == "\n" else " ")
                offset += 1

    cleaned = "".join(result)
    if not scrub_attributes:
        return cleaned

    result = []
    offset = 0
    attribute_depth = 0
    while offset < len(cleaned):
        if attribute_depth == 0:
            attribute = re.match(r"#\s*!?\s*\[", cleaned[offset:]) if cleaned[offset] == "#" else None
            if attribute:
                attribute_depth = 1
                result.extend("\n" if char == "\n" else " " for char in attribute[0])
                offset += attribute.end()
            else:
                result.append(cleaned[offset])
                offset += 1
        else:
            char = cleaned[offset]
            if char == "[":
                attribute_depth += 1
            elif char == "]":
                attribute_depth -= 1
            result.append("\n" if char == "\n" else " ")
            offset += 1
    return "".join(result)


def matching_delimiter(text: str, opening: int, left: str, right: str) -> int | None:
    """The offset of the delimiter that closes `left` at `opening` in masked
    source, or `None`."""
    depth = 0
    for offset in range(opening, len(text)):
        if text[offset] == left:
            depth += 1
        elif text[offset] == right:
            depth -= 1
            if depth == 0:
                return offset
    return None


def split_top_level(text: str, delimiter: str = ",") -> list[str]:
    """The nonempty fields of `text` between delimiters outside parentheses,
    brackets, and braces."""
    fields = []
    start = 0
    depths = {"(": 0, "[": 0, "{": 0}
    closing = {")": "(", "]": "[", "}": "{"}
    for offset, char in enumerate(text):
        if char in depths:
            depths[char] += 1
        elif char in closing:
            depths[closing[char]] -= 1
        if char == delimiter and not any(depths.values()):
            if text[start:offset].strip():
                fields.append(text[start:offset].strip())
            start = offset + 1
    if text[start:].strip():
        fields.append(text[start:].strip())
    return fields


@dataclass(frozen=True)
class Attribute:
    """An attribute: its span, whether it is inner (`#![...]`), and its
    content masked (`code`) and as written (`raw`)."""

    start: int
    end: int
    inner: bool
    code: str
    raw: str


@dataclass(frozen=True)
class Item:
    """A top-level item: its span, kind, name, the masked text before its body
    (`header`), and its outer attributes."""

    start: int
    end: int
    kind: str
    name: str
    header: str
    attributes: tuple[Attribute, ...]


def attributes(text: str) -> list[Attribute]:
    """Every attribute of `text`, at any depth."""
    cleaned = clean_rust_code(text, scrub_attributes=False)
    result = []
    cursor = 0
    pattern = re.compile(r"#\s*(!?)\s*\[")
    while match := pattern.search(cleaned, cursor):
        opening = match.end() - 1
        closing = matching_delimiter(cleaned, opening, "[", "]")
        if closing is None:
            raise ValueError(f"unclosed attribute at offset {match.start()}")
        result.append(Attribute(match.start(), closing + 1, bool(match[1]),
                                cleaned[opening + 1:closing].strip(), text[opening + 1:closing]))
        cursor = closing + 1
    return result


def top_level_items(text: str) -> list[Item]:
    """The top-level items of `text`; raises `ValueError` on an unclosed
    delimiter or item."""
    cleaned = clean_rust_code(text, scrub_attributes=False)
    attrs = {attribute.start: attribute for attribute in attributes(text)}
    result = []
    pending = []
    cursor = 0
    while cursor < len(cleaned):
        if cleaned[cursor].isspace() or cleaned[cursor] == ";":
            cursor += 1
            continue
        if cursor in attrs:
            attribute = attrs[cursor]
            if not attribute.inner:
                pending.append(attribute)
            cursor = attribute.end
            continue
        start = cursor
        # A use tree's braces do not delimit an item body.
        prefix = re.match(r"(?:pub\s*(?:\([^)]*\)\s*)?)?\s*(use|mod|extern\s+crate)\b", cleaned[cursor:])
        is_use = prefix and prefix[1] in {"use", "extern crate"}
        while cursor < len(cleaned):
            char = cleaned[cursor]
            if char in "([":
                closing = matching_delimiter(cleaned, cursor, char, ")" if char == "(" else "]")
                if closing is None:
                    raise ValueError(f"unclosed delimiter at offset {cursor}")
                cursor = closing + 1
            elif char == "{":
                closing = matching_delimiter(cleaned, cursor, "{", "}")
                if closing is None:
                    context = "use tree" if is_use else "item body"
                    raise ValueError(f"unclosed {context} at offset {cursor}")
                if is_use:
                    cursor = closing + 1
                    continue
                header = cleaned[start:cursor].strip()
                cursor = closing + 1
                break
            elif char == ";":
                header = cleaned[start:cursor].strip()
                cursor += 1
                break
            else:
                cursor += 1
        else:
            raise ValueError(f"unterminated Rust item at offset {start}")
        declaration = re.search(r"\b(extern\s+crate|use|mod|fn|impl|struct|enum|union|trait|type|static|const|macro_rules|macro)\b(?:\s+([A-Za-z_]\w*))?", header)
        kind = declaration[1] if declaration else "macro_invocation"
        name = declaration[2] or "" if declaration else ""
        function = re.match(r"(?:pub\s*(?:\([^)]*\)\s*)?)?\s*(?:(?:const|async|unsafe|extern)\s+)*fn\s+([A-Za-z_]\w*)", header)
        if function:
            kind, name = "fn", function[1]
        result.append(Item(start, cursor, kind, name, header, tuple(pending)))
        pending = []
    return result


def cfg_requires_test(code: str) -> bool:
    """Whether the `cfg(...)` attribute `code` is false whenever `test` is."""
    def possible(expression: str) -> set[bool]:
        expression = expression.strip()
        if expression == "test":
            return {False}
        match = re.fullmatch(r"(all|any|not)\s*\((.*)\)", expression, re.DOTALL)
        if not match:
            return {False, True}
        values = [possible(part) for part in split_top_level(match[2])]
        if match[1] == "not":
            return {not value for value in values[0]} if len(values) == 1 else {False, True}
        if match[1] == "all":
            return ({True} if all(True in value for value in values) else set()) | ({False} if any(False in value for value in values) else set())
        return ({True} if any(True in value for value in values) else set()) | ({False} if all(False in value for value in values) else set())

    match = re.fullmatch(r"cfg\s*\((.*)\)", code, re.DOTALL)
    return bool(match) and True not in possible(match[1])


def is_test_attribute(code: str) -> bool:
    """Whether the attribute `code` marks a test, directly or in a `cfg_attr` branch."""
    conditional = re.fullmatch(r"cfg_attr\s*\((.*)\)", code, re.DOTALL)
    if conditional:
        return any(is_test_attribute(part) for part in split_top_level(conditional[1])[1:])
    return bool(re.fullmatch(r"(?:test|(?:\w+::)+test)(?:\s*\(.*\))?", code, re.DOTALL))
