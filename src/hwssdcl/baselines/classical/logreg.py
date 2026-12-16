"""Logistic regression on the flat 450-dim writer vector."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .._base import BaseDetector

__all__ = ["LogRegDetector"]


class LogRegDetector(BaseDetector):
    def __init__(self, C: float = 1.0, class_weight: str = "balanced", **kwargs) -> None:
        super().__init__(C=C, class_weight=class_weight, **kwargs)
        self.model = LogisticRegression(
            C=C, class_weight=class_weight, max_iter=5000, solver="lbfgs", n_jobs=1,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogRegDetector":
        self.model.fit(X, y)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model.predict_proba(X)[:, 1]
