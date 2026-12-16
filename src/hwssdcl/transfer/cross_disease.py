"""Cross-disease transfer: pretrain on one disease, probe the other.

Only a linear probe is refitted on the target labels - what transfers is
the representation, not the decision rule.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

__all__ = ["run_cross_disease", "CrossDiseaseResult"]


@dataclass
class CrossDiseaseResult:
    source: str
    target: str
    auroc_transferred: float
    auroc_random_floor: float
    auroc_in_domain: float
    gap_closed: float


def _fit_probe(H_train: np.ndarray, y_train: np.ndarray,
               H_test: np.ndarray) -> np.ndarray:
    probe = LogisticRegression(class_weight="balanced", max_iter=5000, C=1.0)
    probe.fit(H_train, y_train)
    return probe.predict_proba(H_test)[:, 1]


def run_cross_disease(
    H_source: np.ndarray, y_source: np.ndarray,
    H_target_train: np.ndarray, y_target_train: np.ndarray,
    H_target_test: np.ndarray, y_target_test: np.ndarray,
    random_encoder_floor: float,
    in_domain_auroc: float,
    source_name: str, target_name: str,
    metric,
) -> CrossDiseaseResult:
    """Fit the probe on target labels only and evaluate on held-out target."""
    prob = _fit_probe(H_target_train, y_target_train, H_target_test)
    auc = metric(y_target_test, prob)
    denom = max(in_domain_auroc - random_encoder_floor, 1e-9)
    gap_closed = (auc - random_encoder_floor) / denom
    return CrossDiseaseResult(
        source=source_name, target=target_name,
        auroc_transferred=float(auc),
        auroc_random_floor=float(random_encoder_floor),
        auroc_in_domain=float(in_domain_auroc),
        gap_closed=float(gap_closed),
    )
