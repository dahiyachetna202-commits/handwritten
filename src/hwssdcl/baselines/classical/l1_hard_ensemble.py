"""L1 feature selection followed by a hard-voting ensemble (Akyurek et al., 2026)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .._base import BaseDetector

__all__ = ["L1HardEnsemble"]


class L1HardEnsemble(BaseDetector):
    def __init__(self, l1_C: float = 0.1, ensemble_size: int = 3, **kwargs) -> None:
        super().__init__(l1_C=l1_C, ensemble_size=ensemble_size, **kwargs)
        self.selector = LogisticRegression(penalty="l1", C=l1_C, solver="liblinear",
                                           class_weight="balanced", max_iter=1000)
        estimators = [
            ("lr", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)),
            ("svm", SVC(C=1.0, kernel="rbf", gamma="scale",
                        probability=True, class_weight="balanced")),
            ("xgb", XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05,
                                  eval_metric="logloss", n_jobs=1, random_state=0)),
        ]
        self.voter = VotingClassifier(estimators=estimators[: ensemble_size],
                                      voting="soft")
        self.pipeline = Pipeline([("selector", self.selector), ("vote", self.voter)])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "L1HardEnsemble":
        # Fit selector first and use its non-zero coefficients as a mask.
        self.selector.fit(X, y)
        mask = np.ravel(self.selector.coef_) != 0.0
        if mask.sum() < 5:
            mask = np.ones_like(mask)
        self.mask_ = mask
        self.voter.fit(X[:, mask], y)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.voter.predict_proba(X[:, self.mask_])[:, 1]
