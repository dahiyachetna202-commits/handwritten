"""Fuzzy-clustering hybrid [Ul Rehman & Mitra, Information, 2025].

Soft-cluster assignments from fuzzy c-means replace one-hot cluster labels
as additional features fed into an XGBoost detector.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from xgboost import XGBClassifier

from .._base import BaseDetector

__all__ = ["FuzzyHybridUlRehman2025"]


def _fuzzy_memberships(X: np.ndarray, centers: np.ndarray, fuzzifier: float = 2.0,
                      eps: float = 1e-9) -> np.ndarray:
    """Return (N, C) soft membership degrees for each sample and cluster."""
    # d_ic = ||x_i - c_c||
    diff = X[:, None, :] - centers[None, :, :]
    d = np.sqrt((diff * diff).sum(axis=-1)) + eps
    exponent = 2.0 / (fuzzifier - 1.0)
    inv = 1.0 / d**exponent
    return inv / inv.sum(axis=1, keepdims=True)


class FuzzyHybridUlRehman2025(BaseDetector):
    def __init__(self, n_clusters: int = 4, fuzzifier: float = 2.0, **kwargs) -> None:
        super().__init__(n_clusters=n_clusters, fuzzifier=fuzzifier, **kwargs)
        self.centers_: np.ndarray | None = None
        self.model = XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.05,
            eval_metric="logloss", n_jobs=1, random_state=0,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FuzzyHybridUlRehman2025":
        km = KMeans(n_clusters=self.params["n_clusters"], n_init=10, random_state=0)
        km.fit(X)
        self.centers_ = km.cluster_centers_
        memberships = _fuzzy_memberships(X, self.centers_, fuzzifier=self.params["fuzzifier"])
        Xaug = np.concatenate([X, memberships], axis=1)
        self.model.fit(Xaug, y)
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        memberships = _fuzzy_memberships(X, self.centers_, fuzzifier=self.params["fuzzifier"])
        Xaug = np.concatenate([X, memberships], axis=1)
        return self.model.predict_proba(Xaug)[:, 1]
