"""Attention-weight aggregation by task (Fig. 6, bottom panels)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

__all__ = ["attention_by_task"]


def attention_by_task(
    attention_weights: list[np.ndarray],    # per-writer (T_i,) attention vectors
    task_indices:      list[np.ndarray],    # per-writer (T_i,) task-type indices
    labels:            list[int],
    n_tasks: int,
) -> dict[int, dict[str, float]]:
    """Return a dict ``task_idx -> {patients_mean, controls_mean}``."""
    sum_pat: dict[int, float] = defaultdict(float)
    cnt_pat: dict[int, int] = defaultdict(int)
    sum_ctrl: dict[int, float] = defaultdict(float)
    cnt_ctrl: dict[int, int] = defaultdict(int)
    for w, (a_w, t_w, y_w) in enumerate(zip(attention_weights, task_indices, labels)):
        for a, t in zip(a_w, t_w):
            if y_w == 1:
                sum_pat[int(t)] += float(a); cnt_pat[int(t)] += 1
            else:
                sum_ctrl[int(t)] += float(a); cnt_ctrl[int(t)] += 1
    out: dict[int, dict[str, float]] = {}
    for t in range(n_tasks):
        out[t] = {
            "patients_mean": sum_pat[t] / max(cnt_pat[t], 1),
            "controls_mean": sum_ctrl[t] / max(cnt_ctrl[t], 1),
        }
    return out
