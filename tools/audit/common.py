"""The crates of the repository, their Rust sources, and the finding record."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Crate:
    """A Cargo package of the repository: its directory and Rust source roots."""

    directory: str
    sources: tuple[str, ...]

    @property
    def path(self) -> Path:
        return ROOT / self.directory


# The library, its benchmarks, and the ULP checker. Each file under
# `examples/` or `benches/` is the root of its own target.
CRATES = (
    Crate("", ("src", "examples")),
    Crate("bench", ("src", "benches")),
    Crate("tools/ulp", ("src",)),
)


@dataclass(frozen=True)
class Finding:
    """One violated rule: its kind, the file relative to the root, the line,
    and the detail."""

    kind: str
    path: str
    line: int
    detail: str


def rust_source_paths() -> list[Path]:
    """The Rust sources and build scripts of every crate."""
    paths = set()
    for crate in CRATES:
        paths.update(path for source in crate.sources for path in (crate.path / source).rglob("*.rs"))
        if (crate.path / "build.rs").is_file():
            paths.add(crate.path / "build.rs")
    return sorted(paths)


def crate_root_module(path: Path) -> str:
    """The module path, from the repository root, that `crate::` denotes in
    `path`: the `src` of the crate whose directory is the longest prefix of
    `path`, or the file itself for a target under `examples/` or `benches/`."""
    relative = path.resolve().relative_to(ROOT)
    crate = max((crate for crate in CRATES if not crate.directory or relative.is_relative_to(crate.directory)),
                key=lambda crate: len(crate.directory))
    if relative.relative_to(crate.directory).parts[0] == "src":
        return "::".join((*Path(crate.directory).parts, "src"))
    return "::".join(relative.with_suffix("").parts)


def is_test_path(path: Path) -> bool:
    """Whether `path` is a `tests.rs` or lies in a `tests` or `benches` directory."""
    resolved = path.resolve()
    parts = resolved.relative_to(ROOT).parts if resolved.is_relative_to(ROOT) else path.parts
    return path.name == "tests.rs" or any(part in {"tests", "benches"} for part in parts)
