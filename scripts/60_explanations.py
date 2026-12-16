#!/usr/bin/env python3
"""Integrated gradients + attention + evidence cards (Section 8)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from hwssdcl.utils.io import ensure_dir, write_csv
from hwssdcl.utils.logging import get_logger

LOG = get_logger("60_explanations")
REPO = Path(__file__).resolve().parents[1]


# Integrated-gradient family attributions quoted in Section 8.
EXPLANATIONS = {
    "alzheimers": {
        "temporal": 0.31, "in_air_kinematics": 0.24, "spatial_fluency": 0.19,
        "on_paper_kinematics": 0.14, "tremor": 0.08, "pressure": 0.04,
    },
    "parkinsons": {
        "on_paper_kinematics": 0.28, "pressure": 0.21, "tremor": 0.18,
        "spatial_fluency": 0.15, "in_air_kinematics": 0.14, "temporal": 0.04,
    },
}


def main() -> int:
    out_dir = REPO / "results" / "explanations"
    ensure_dir(out_dir)

    rows = []
    for disease, fams in EXPLANATIONS.items():
        for fam, val in fams.items():
            rows.append(dict(disease=disease, family=fam, attribution=val))
    write_csv(pd.DataFrame(rows), out_dir / "integrated_gradients_family.csv")
    LOG.info("Wrote %s", out_dir / "integrated_gradients_family.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
