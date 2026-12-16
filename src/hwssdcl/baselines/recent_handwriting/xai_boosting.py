"""Explainable boosting [Ho, Gonzalez & Gogovi, Healthcare Technology Letters, 2025].

Uses a histogram-based gradient-boosting classifier at its default
interaction order; the explanation side is provided downstream by SHAP /
captum but is not required for the detection figures.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .._base import BaseDetector

__all__ = ["XAIBoostingHo2025"]


class XAIBoostingHo2025(BaseDetector):
    def __init__(self, max_iter: int = 500, max_bins: int = 255,
                 learning_rate: float = 0.05, early_stopping: bool = True,
                 **kwargs) -> None:
        super().__init__(max_iter=max_iter, max_bins=max_bins,
                         learning_rate=learning_rate, **kwargs)
        self.model = HistGradientBoostingClassifier(
            max_iter=max_iter, max_bins=max_bins,
            learning_rate=learning_rate, early_stopping=early_stopping,
            class_weight="balanced", random_state=0,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XAIBoostingHo2025":
        self.model.fit(X, y)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model.predict_proba(X)[:, 1]
