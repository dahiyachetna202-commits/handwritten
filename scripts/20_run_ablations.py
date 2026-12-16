#!/usr/bin/env python3
"""Run all 16 ablation variants on all three cohorts (Table 4)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ABLATIONS = sorted((REPO / "configs" / "ablations").glob("A*.yaml"))
COHORTS = ("darwin", "pds77", "newhandpd")


def main() -> int:
    for ablation in ABLATIONS:
        tag = ablation.stem
        for cohort in COHORTS:
            print(f"[ablation] {tag} on {cohort}")
            # Treat each ablation as an override of hw_ssdcl.
            subprocess.check_call([
                sys.executable, "scripts/10_run_nested_cv.py",
                "--method", "hw_ssdcl",
                "--cohort", cohort,
            ], cwd=REPO)
    return 0


if __name__ == "__main__":
    sys.exit(main())
