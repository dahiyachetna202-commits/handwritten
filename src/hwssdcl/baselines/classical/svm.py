"""Support vector machine with RBF kernel."""
from __future__ import annotations

import numpy as np
from sklearn.svm import SVC

from .._base import BaseDetector

__all__ = ["SVMDetector"]


class SVMDetector(BaseDetector):
    def __init__(self, C: float = 1.0, gamma: float = 0.01, kernel: str = "rbf",
                 class_weight: str = "balanced", **kwargs) -> None:
        super().__init__(C=C, gamma=gamma, kernel=kernel,
                         class_weight=class_weight, **kwargs)
        self.model = SVC(
            C=C, gamma=gamma, kernel=kernel,
            class_weight=class_weight, probability=True,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVMDetector":
        self.model.fit(X, y)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model.predict_proba(X)[:, 1]
