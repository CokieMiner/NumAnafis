"""Command-line entry of the repository tools: `python3 -m tools COMMAND`."""

import argparse
import sys
from importlib import import_module

# Each command: its module and function, imported on use, and its summary.
COMMANDS = {
    "audit": ("tools.audit.cli", "main", "check Rust structure, proofs, Markdown mathematics, imports, and the API"),
    "certify": ("tools.certify", "main", "run the certificates of the kernels"),
}


def main(argv: list[str] | None = None) -> int:
    """Run one command with the remaining arguments and report its failure."""
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python3 -m tools", description="NumAnaFis development tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="commands:\n" + "\n".join(f"  {name:10} {summary}" for name, (_, _, summary) in COMMANDS.items()))
    parser.add_argument("command", choices=COMMANDS)
    if not arguments:
        parser.print_help()
        return 0
    module, function, _ = COMMANDS[parser.parse_args(arguments[:1]).command]
    try:
        return getattr(import_module(module), function)(arguments[1:])
    except (ValueError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
