"""Nadeau-Bengio corrected resampled t-test (Nadeau & Bengio, 2003).

Variance term 1/K + 1/(f-1) is dominated by the train-test ratio of
five-fold CV (K=5, train/test = 4). The test is reported as a conservative
complement to the cluster bootstrap in Section 6.2 of the paper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t as _t

__all__ = ["nadeau_bengio_t_test", "NBResult"]


@dataclass
class NBResult:
    estimate: float
    t: float
    p: float
    df: int


def nadeau_bengio_t_test(
    fold_diffs: np.ndarray,       # per-fold difference of the two methods
    n_folds: int = 5,
    train_test_ratio: float = 4.0,
) -> NBResult:
    diffs = np.asarray(fold_diffs, dtype=np.float64)
    n = diffs.size
    mean = float(diffs.mean())
    var = float(diffs.var(ddof=1))
    correction = (1.0 / n_folds + 1.0 / train_test_ratio)
    se = np.sqrt(max(var * correction, 1e-12))
    t_stat = mean / se if se > 0 else 0.0
    df = max(n - 1, 1)
    p = 2.0 * (1.0 - _t.cdf(abs(t_stat), df))
    return NBResult(estimate=mean, t=float(t_stat), p=float(p), df=df)
