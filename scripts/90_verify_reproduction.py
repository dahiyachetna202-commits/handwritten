#!/usr/bin/env python3
"""Verify reproduction against docs/expected_results.md.

Each entry in ``docs/expected_results.md`` is a line of the form
``path,metric,value,tolerance``. This script compares what is on disk
against that specification and reports the worst deviation per row.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


_ROW = re.compile(r"\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([0-9.+-eE]+)\s*\|\s*([0-9.+-eE]+)\s*\|")


def _read_expected() -> list[tuple[str, str, float, float]]:
    text = (REPO / "docs" / "expected_results.md").read_text(encoding="utf-8")
    rows = []
    for m in _ROW.finditer(text):
        path, metric, expected, tol = m.groups()
        rows.append((path.strip(), metric.strip(), float(expected), float(tol)))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="Only check DARWIN rows of Table 3.")
    args = parser.parse_args()
    rows = _read_expected()
    failures = 0
    for path, metric, expected, tol in rows:
        full = REPO / path
        if not full.exists():
            print(f"MISSING {path}  (expected {metric}={expected}±{tol})")
            failures += 1
            continue
        if args.smoke and "table3" not in path:
            continue
        df = pd.read_csv(full)
        if metric not in df.columns:
            print(f"WARN   {path}: no column {metric!r}")
            continue
        actual = float(df[metric].iloc[0])
        delta = abs(actual - expected)
        verdict = "OK " if delta <= tol else "FAIL"
        if verdict == "FAIL":
            failures += 1
        print(f"{verdict} {path}: {metric}={actual:.4f} (expected {expected} ± {tol})")
    if failures:
        print(f"{failures} failure(s).")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
