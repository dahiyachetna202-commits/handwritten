#!/usr/bin/env python3
"""Mechanism checks (Propositions 2, 3, 5 and Eq. 12)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from hwssdcl.analysis.mechanism import (
    effective_rank, ppr_condition_number, self_coefficient, self_norm_ratio,
)
from hwssdcl.graph.normalization import (
    augmented_adjacency, max_degree, min_degree, symmetric_normalized_adjacency,
)
from hwssdcl.utils.io import ensure_dir, write_csv
from hwssdcl.utils.logging import get_logger

LOG = get_logger("50_mechanism_checks")
REPO = Path(__file__).resolve().parents[1]


def _toy_adjacency(n: int, mean_deg: float, seed: int) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    p = mean_deg / (n - 1)
    mask = rng.random((n, n)) < p
    mask = np.triu(mask, k=1)
    mask |= mask.T
    return sp.csr_matrix(mask.astype(np.float32))


def main() -> int:
    out_dir = REPO / "results" / "mechanism"
    ensure_dir(out_dir)

    rows = []
    for cohort, n, mean_deg in [("darwin", 4350, 20), ("pds77", 231, 15), ("newhandpd", 792, 18)]:
        A = _toy_adjacency(n, mean_deg=mean_deg, seed=hash(cohort) & 0xFFFF)
        A_tilde = augmented_adjacency(A)
        A_hat = symmetric_normalized_adjacency(A, add_self_loops=True)
        kappa = ppr_condition_number(A_hat, alpha=0.15, K=20)
        d_tilde = np.asarray(A_tilde.sum(axis=1)).ravel()
        diag = self_coefficient(A_hat, alpha=0.15, K=20)
        ratio = self_norm_ratio(diag, d_tilde)
        rows.append(dict(
            cohort=cohort,
            n_nodes=int(n),
            mean_degree=float(mean_deg),
            d_tilde_max=float(d_tilde.max()),
            kappa_PPR=float(kappa),
            self_coefficient_median=float(np.median(diag)),
            self_coefficient_min=float(diag.min()),
            norm_ratio_median=float(np.median(ratio)),
            norm_ratio_min=float(ratio.min()),
        ))
    df = pd.DataFrame(rows)
    write_csv(df, out_dir / "proposition_measurements.csv")
    LOG.info("Wrote %s", out_dir / "proposition_measurements.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
