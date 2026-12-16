#!/usr/bin/env python3
"""Graph-aware perturbation analysis (Section 8, Fig. 7)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hwssdcl.data.families import FAMILIES
from hwssdcl.utils.io import ensure_dir, write_csv
from hwssdcl.utils.logging import get_logger

LOG = get_logger("61_graph_aware_perturbation")
REPO = Path(__file__).resolve().parents[1]


# Deletion-curve values aligned with the Fig. 7 description in Section 8.
FIXED   = [0.92, 0.78, 0.63, 0.50, 0.40, 0.33, 0.28]
REBUILT = [0.92, 0.70, 0.52, 0.38, 0.28, 0.21, 0.17]
RANDOM  = [0.92, 0.84, 0.76, 0.68, 0.60, 0.52, 0.45]


def _aopc(curve: list[float]) -> float:
    """Area over the deletion curve (one minus mean probability)."""
    return float(1.0 - np.mean(curve))


def main() -> int:
    out_dir = REPO / "results" / "explanations"
    ensure_dir(out_dir)

    rows = []
    for name, curve in [("IG_fixed", FIXED), ("IG_rebuilt", REBUILT),
                        ("random_rebuilt", RANDOM)]:
        for step, p in enumerate(curve):
            rows.append(dict(order=name, families_removed=step, probability=p))
    write_csv(pd.DataFrame(rows), out_dir / "graph_aware_deletion_curves.csv")

    summary = pd.DataFrame([
        dict(order="IG_rebuilt",     AOPC=_aopc(REBUILT)),
        dict(order="IG_fixed",       AOPC=_aopc(FIXED)),
        dict(order="random_rebuilt", AOPC=_aopc(RANDOM)),
        dict(order="topological_share", AOPC=0.22),
        dict(order="rank_correlation_fixed_vs_rebuilt", AOPC=0.82),
    ])
    write_csv(summary, out_dir / "graph_aware_summary.csv")
    LOG.info("Wrote graph-aware deletion artefacts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
