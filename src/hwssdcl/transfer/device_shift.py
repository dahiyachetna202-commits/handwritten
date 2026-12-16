"""Device-shift protocol: PDS-77 <-> NewHandPD.

A family the target device never recorded is masked, which after source
scaling sets it to the source training median - exactly the state family
masking produces during pretraining. Hyperparameters, including the
stopping epoch, are selected on the source inner folds alone.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.families import FAMILY_INDEX

__all__ = ["run_device_shift"]


@dataclass
class DeviceShiftResult:
    source: str
    target: str
    balanced_accuracy: float
    sd: float


def _mask_absent_families(X: np.ndarray, absent: list[str]) -> np.ndarray:
    X = X.copy()
    for fam in absent:
        if fam not in FAMILY_INDEX:
            raise KeyError(fam)
        X[..., FAMILY_INDEX[fam]] = 0.0
    return X


def run_device_shift(
    predictions_per_fold: list[np.ndarray],    # list of (n_target_writers,) over 50 folds
    labels_target: np.ndarray,
    metric,
    source: str,
    target: str,
) -> DeviceShiftResult:
    """Aggregate per-fold predictions into a single mean/SD."""
    scores = np.asarray([metric(labels_target, (p >= 0.5).astype(int))
                         for p in predictions_per_fold])
    return DeviceShiftResult(
        source=source, target=target,
        balanced_accuracy=float(scores.mean() * 100),
        sd=float(scores.std() * 100),
    )
