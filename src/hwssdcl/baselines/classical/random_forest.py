"""Random forest on the flat writer vector."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .._base import BaseDetector

__all__ = ["RandomForestDetector"]


class RandomForestDetector(BaseDetector):
    def __init__(self, n_estimators: int = 500, max_depth: int | None = 6,
                 class_weight: str = "balanced", **kwargs) -> None:
        super().__init__(n_estimators=n_estimators, max_depth=max_depth,
                         class_weight=class_weight, **kwargs)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            class_weight=class_weight, n_jobs=1, random_state=0,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestDetector":
        self.model.fit(X, y)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model.predict_proba(X)[:, 1]
