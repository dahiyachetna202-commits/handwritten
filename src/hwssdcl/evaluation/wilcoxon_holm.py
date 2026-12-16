"""Wilcoxon signed-rank test on paired fold scores, with Holm correction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon

__all__ = ["wilcoxon_holm", "WilcoxonResult"]


@dataclass
class WilcoxonResult:
    statistics: list[float]
    p_raw: list[float]
    p_holm: list[float]
    rejected_at_05: list[bool]


def wilcoxon_holm(diffs_per_comparison: list[np.ndarray]) -> WilcoxonResult:
    stats = []
    p_raw = []
    for diffs in diffs_per_comparison:
        res = wilcoxon(diffs, alternative="two-sided", zero_method="pratt")
        stats.append(float(res.statistic))
        p_raw.append(float(res.pvalue))
    # Holm correction
    m = len(p_raw)
    order = np.argsort(p_raw)
    p_adj = np.ones(m)
    cur = 0.0
    for rank, i in enumerate(order):
        cur = max(cur, (m - rank) * p_raw[i])
        p_adj[i] = min(cur, 1.0)
    return WilcoxonResult(
        statistics=stats,
        p_raw=p_raw,
        p_holm=list(p_adj),
        rejected_at_05=[p < 0.05 for p in p_adj],
    )
