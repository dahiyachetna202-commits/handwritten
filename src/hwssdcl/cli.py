"""Thin CLI: ``hwssdcl-run <subcommand>``.

Delegates to the scripts under ``scripts/`` so there is one and only one
place where protocol parameters are documented.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

__all__ = ["main"]

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hwssdcl-run")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("features",   help="Extract characteristics from raw signals.")
    sub.add_parser("splits",     help="Build the nested writer-level split files.")
    sub.add_parser("main",       help="Run every method on every cohort.")
    sub.add_parser("ablations",  help="Run the 16 ablations.")
    sub.add_parser("transfer",   help="Run device and cross-disease transfer.")
    sub.add_parser("sensitivity",help="Run the sensitivity suite.")
    sub.add_parser("mechanism",  help="Run the propositional checks.")
    sub.add_parser("explain",    help="Produce integrated gradients and attention.")
    sub.add_parser("stats",      help="Run the statistical tests.")
    sub.add_parser("tables",     help="Regenerate tables.")
    sub.add_parser("figures",    help="Regenerate figures.")
    sub.add_parser("verify",     help="Check results against expected_results.md.")

    args = parser.parse_args(argv)
    target = args.cmd
    print(f"-> make {target}")
    return subprocess.call(["make", target], cwd=SCRIPTS_DIR.parent)


if __name__ == "__main__":
    sys.exit(main())
