"""Thin wrapper around TabPFN [Hollmann et al., Nature, 2025].

Used without tuning on the same folds, as the paper describes
(Section 6.2).
"""
from __future__ import annotations

import numpy as np

from .._base import BaseDetector

__all__ = ["TabPFNDetector"]


class TabPFNDetector(BaseDetector):
    def __init__(self, n_ensemble: int = 4, **kwargs) -> None:
        super().__init__(n_ensemble=n_ensemble, **kwargs)
        from tabpfn import TabPFNClassifier
        self.model = TabPFNClassifier(
            n_estimators=n_ensemble, device="cpu", ignore_pretraining_limits=True,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabPFNDetector":
        self.model.fit(X, y)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model.predict_proba(X)[:, 1]
