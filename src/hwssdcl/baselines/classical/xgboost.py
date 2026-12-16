"""XGBoost detector (Chen & Guestrin, 2016)."""
from __future__ import annotations

import numpy as np

from .._base import BaseDetector

__all__ = ["XGBoostDetector"]


class XGBoostDetector(BaseDetector):
    def __init__(self, n_estimators: int = 1000, max_depth: int = 6,
                 learning_rate: float = 0.05, subsample: float = 0.8,
                 early_stopping_rounds: int = 50, **kwargs) -> None:
        super().__init__(n_estimators=n_estimators, max_depth=max_depth,
                         learning_rate=learning_rate, subsample=subsample,
                         early_stopping_rounds=early_stopping_rounds, **kwargs)
        from xgboost import XGBClassifier
        self.model = XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=subsample,
            eval_metric="logloss", tree_method="hist", n_jobs=1,
            random_state=0,
        )
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBoostDetector":
        self.model.fit(X, y, verbose=False)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model.predict_proba(X)[:, 1]
