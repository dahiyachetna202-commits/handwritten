"""DeLong test for paired AUROCs (DeLong, DeLong & Clarke-Pearson, 1988).

Writer-level: each writer contributes one score (the mean of their ten
out-of-fold probabilities).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

__all__ = ["delong_test", "DeLongResult"]


@dataclass
class DeLongResult:
    auc_a: float
    auc_b: float
    diff: float
    ci_low: float
    ci_high: float
    z: float
    p: float


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    x_sorted = x[order]
    ranks = np.empty_like(x, dtype=np.float64)
    i = 0
    while i < x.size:
        j = i
        while j < x.size - 1 and x_sorted[j + 1] == x_sorted[i]:
            j += 1
        r = (i + j) / 2 + 1
        ranks[order[i:j + 1]] = r
        i = j + 1
    return ranks


def _delong_covariance(scores: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute AUCs and covariance of several scores against a common label."""
    k, n = scores.shape
    n_pos = int(pos.sum())
    n_neg = n - n_pos
    aucs = np.empty(k)
    V10 = np.empty((k, n_pos))
    V01 = np.empty((k, n_neg))
    for r in range(k):
        s = scores[r]
        pos_s = s[pos == 1]
        neg_s = s[pos == 0]
        tx = _midrank(pos_s)
        ty = _midrank(neg_s)
        txy = _midrank(np.concatenate([pos_s, neg_s]))
        aucs[r] = (txy[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        V10[r] = (txy[:n_pos] - tx) / n_neg
        V01[r] = 1.0 - (txy[n_pos:] - ty) / n_pos
    # Cov(AUC_i, AUC_j) = Cov(V10_i, V10_j)/n_pos + Cov(V01_i, V01_j)/n_neg
    S10 = np.cov(V10)
    S01 = np.cov(V01)
    if S10.ndim == 0: S10 = S10.reshape(1, 1)
    if S01.ndim == 0: S01 = S01.reshape(1, 1)
    cov = S10 / n_pos + S01 / n_neg
    return aucs, cov


def delong_test(
    y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray,
    alpha: float = 0.05,
) -> DeLongResult:
    scores = np.stack([scores_a, scores_b], axis=0)
    aucs, cov = _delong_covariance(scores, y_true)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    se = np.sqrt(max(var, 1e-12))
    z = diff / se
    p = 2.0 * (1.0 - norm.cdf(abs(z)))
    half = norm.ppf(1 - alpha / 2) * se
    return DeLongResult(
        auc_a=float(aucs[0]), auc_b=float(aucs[1]),
        diff=diff, ci_low=diff - half, ci_high=diff + half,
        z=float(z), p=float(p),
    )
