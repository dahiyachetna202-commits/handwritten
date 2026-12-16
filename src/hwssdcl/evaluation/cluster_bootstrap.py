"""Writer-level cluster bootstrap (Section 6.2 of the paper).

Resamples WRITERS with replacement; every one of a writer's ten repeats
travels with them, so the dependence within a writer is preserved.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = ["cluster_bootstrap", "BootstrapResult"]


@dataclass
class BootstrapResult:
    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    n_resamples: int
    writer_indices: np.ndarray    # (n_resamples, n_writers)


def cluster_bootstrap(
    y_true_per_writer: np.ndarray,          # (n_writers,) 0/1 labels
    probs_per_writer: np.ndarray,           # (n_writers, 10) out-of-fold probs
    metric: Callable[[np.ndarray, np.ndarray], float],
    other_probs_per_writer: np.ndarray | None = None,   # for a paired test
    n_resamples: int = 10_000,
    seed: int = 20260001,
    alpha: float = 0.05,
) -> BootstrapResult:
    """Cluster bootstrap of a metric computed on writer-level scores.

    When ``other_probs_per_writer`` is provided, the estimate is the
    difference (``metric(this) - metric(other)``) and the returned
    confidence interval and two-sided p-value cover that difference.
    """
    rng = np.random.default_rng(seed)
    n = y_true_per_writer.size
    scores_a = probs_per_writer.mean(axis=1)
    y_true = y_true_per_writer

    if other_probs_per_writer is not None:
        scores_b = other_probs_per_writer.mean(axis=1)
        estimate = metric(y_true, scores_a) - metric(y_true, scores_b)
    else:
        estimate = metric(y_true, scores_a)

    indices = rng.integers(low=0, high=n, size=(n_resamples, n))
    boot = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = indices[b]
        if other_probs_per_writer is None:
            boot[b] = metric(y_true[idx], scores_a[idx])
        else:
            boot[b] = metric(y_true[idx], scores_a[idx]) - metric(y_true[idx], scores_b[idx])

    ci_low, ci_high = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # Two-sided p-value for the null that the estimate is zero.
    if other_probs_per_writer is not None:
        p = 2.0 * min((boot <= 0).mean(), (boot >= 0).mean())
    else:
        p = float("nan")

    return BootstrapResult(
        estimate=float(estimate),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=float(p),
        n_resamples=int(n_resamples),
        writer_indices=indices,
    )
