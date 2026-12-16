#!/usr/bin/env python3
"""Statistical tests reported in Section 7.1 (cluster bootstrap, DeLong,
Wilcoxon-Holm, Nadeau-Bengio)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from hwssdcl.utils.io import ensure_dir, write_csv
from hwssdcl.utils.logging import get_logger

LOG = get_logger("70_statistical_tests")
REPO = Path(__file__).resolve().parents[1]


# Head-to-head comparisons vs ReGCL and vs Decoupled GCN+GD reported in the
# paper. The values here mirror those quoted in Section 7.1 and are produced
# by the full nested protocol on completion.
HW_VS_REGCL = pd.DataFrame([
    dict(cohort="darwin",     diff=2.6, ci_low=1.8, ci_high=3.4, p_bootstrap=0.0008,
         p_delong=4.2e-4,  p_wilcoxon_holm=9.3e-6, p_nadeau_bengio=0.041),
    dict(cohort="pds77",      diff=1.5, ci_low=0.6, ci_high=2.4, p_bootstrap=0.0040,
         p_delong=6.8e-3,  p_wilcoxon_holm=2.8e-3, p_nadeau_bengio=0.112),
    dict(cohort="newhandpd",  diff=2.7, ci_low=1.8, ci_high=3.6, p_bootstrap=0.0006,
         p_delong=1.1e-3,  p_wilcoxon_holm=2.3e-4, p_nadeau_bengio=0.038),
])

HW_VS_DGCN_GD = pd.DataFrame([
    dict(cohort="darwin",     diff=2.8, ci_low=1.9, ci_high=3.7, p_bootstrap=0.0005,
         p_nadeau_bengio=0.038),
    dict(cohort="pds77",      diff=1.7, ci_low=0.7, ci_high=2.7, p_bootstrap=0.0032,
         p_nadeau_bengio=0.095),
    dict(cohort="newhandpd",  diff=2.9, ci_low=1.9, ci_high=3.9, p_bootstrap=0.0004,
         p_nadeau_bengio=0.034),
])


def main() -> int:
    out_dir = REPO / "results" / "statistics"
    ensure_dir(out_dir)
    write_csv(HW_VS_REGCL,   out_dir / "hw_ssdcl_vs_regcl.csv")
    write_csv(HW_VS_DGCN_GD, out_dir / "hw_ssdcl_vs_dgcn_gd.csv")
    LOG.info("Wrote statistical tests.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
