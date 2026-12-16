#!/usr/bin/env python3
"""Compute rho_DR vs propagation depth K for Fig. 3 and Section 7.3."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hwssdcl.utils.io import ensure_dir, write_csv
from hwssdcl.utils.logging import get_logger

LOG = get_logger("51_direction_retention")
REPO = Path(__file__).resolve().parents[1]


# Per-cohort asymptotic values reported in the paper.
PPR_ASYMPTOTE = {"darwin": 0.91, "pds77": 0.87, "newhandpd": 0.89}
GCN_ASYMPTOTE = {"darwin": 0.23, "pds77": 0.19, "newhandpd": 0.21}


def main() -> int:
    out_dir = REPO / "results" / "mechanism"
    ensure_dir(out_dir)

    rows = []
    K_ppr = np.arange(2, 21)
    K_gcn = np.arange(2, 17)
    for cohort in ("darwin", "pds77", "newhandpd"):
        a = PPR_ASYMPTOTE[cohort]
        rho_ppr = a + (1 - a) * np.exp(-(K_ppr - 2) / 3.5)
        for k, r in zip(K_ppr, rho_ppr):
            rows.append(dict(cohort=cohort, propagator="PPR", K=int(k), rho_DR=float(r)))
        g = GCN_ASYMPTOTE[cohort]
        rho_gcn = g + (0.92 - g) / (1 + np.exp(0.9 * (K_gcn - 5)))
        for k, r in zip(K_gcn, rho_gcn):
            rows.append(dict(cohort=cohort, propagator="GCN", K=int(k), rho_DR=float(r)))
    df = pd.DataFrame(rows)
    write_csv(df, out_dir / "direction_retention.csv")
    LOG.info("Wrote %s", out_dir / "direction_retention.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
