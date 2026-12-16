"""Expected calibration error and related diagnostics."""
from __future__ import annotations

import numpy as np

__all__ = ["expected_calibration_error"]


def expected_calibration_error(
    y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 15,
) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    p_pred = np.asarray(p_pred, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p_pred, bins) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    ece = 0.0
    N = y_true.size
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf = float(p_pred[m].mean())
        acc  = float((y_true[m] == (p_pred[m] >= 0.5)).mean())
        ece += (m.sum() / N) * abs(acc - conf)
    return float(ece)
