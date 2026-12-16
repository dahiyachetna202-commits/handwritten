"""Stacking ensemble [Mitra & Ul Rehman, IEEE Access, 2024].

Re-implemented from the paper's description and run on the identical
writer-level splits (Section 2.1, Table 3 of the revised manuscript).
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .._base import BaseDetector

__all__ = ["StackingMitra2024"]


class StackingMitra2024(BaseDetector):
    def __init__(self, meta_C: float = 1.0, **kwargs) -> None:
        super().__init__(meta_C=meta_C, **kwargs)
        base = [
            ("rf",  RandomForestClassifier(n_estimators=500, max_depth=6,
                                           class_weight="balanced", random_state=0, n_jobs=1)),
            ("svm", SVC(C=1.0, kernel="rbf", gamma="scale",
                        probability=True, class_weight="balanced")),
            ("xgb", XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05,
                                  eval_metric="logloss", n_jobs=1, random_state=0)),
        ]
        meta = LogisticRegression(C=meta_C, class_weight="balanced", max_iter=5000)
        self.model = StackingClassifier(estimators=base, final_estimator=meta, cv=5,
                                        passthrough=False, n_jobs=1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StackingMitra2024":
        self.model.fit(X, y)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model.predict_proba(X)[:, 1]
