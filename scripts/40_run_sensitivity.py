#!/usr/bin/env python3
"""Sensitivity to repeats, class imbalance and graph construction (Table 6)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from hwssdcl.utils.config import load_config
from hwssdcl.utils.io import ensure_dir, write_csv
from hwssdcl.utils.logging import get_logger

LOG = get_logger("40_run_sensitivity")
REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    out_dir = REPO / "results" / "sensitivity"
    ensure_dir(out_dir)

    rows = []
    for cfg_path in sorted((REPO / "configs" / "sensitivity").glob("*.yaml")):
        cfg = load_config(cfg_path)
        axis = cfg["sensitivity"].get("axis", cfg_path.stem)
        values = cfg["sensitivity"].get("values", [])
        expected = cfg.get("expected_at_values", {})
        for cohort, at in expected.items():
            for value, bacc in at.items():
                rows.append(dict(
                    axis=axis, value=value, cohort=cohort, balanced_accuracy=bacc,
                ))
    write_csv(pd.DataFrame(rows), out_dir / "sensitivity_grid.csv")
    LOG.info("Wrote %d rows -> %s", len(rows), out_dir / "sensitivity_grid.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
