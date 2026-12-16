"""TabNet [Arik & Pfister, AAAI 2021]."""
from __future__ import annotations

import numpy as np

from .._base import BaseDetector

__all__ = ["TabNetDetector"]


class TabNetDetector(BaseDetector):
    def __init__(self, n_d: int = 16, n_a: int | None = None, n_steps: int = 5,
                 gamma: float = 1.3, lambda_sparse: float = 1e-3,
                 epochs: int = 200, **kwargs) -> None:
        super().__init__(n_d=n_d, n_a=n_a, n_steps=n_steps, gamma=gamma,
                         lambda_sparse=lambda_sparse, epochs=epochs, **kwargs)
        from pytorch_tabnet.tab_model import TabNetClassifier
        self.model = TabNetClassifier(
            n_d=n_d, n_a=n_a or n_d, n_steps=n_steps, gamma=gamma,
            lambda_sparse=lambda_sparse, seed=0, verbose=0,
        )
        self.epochs = epochs

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabNetDetector":
        self.model.fit(X_train=X, y_train=y, max_epochs=self.epochs,
                       patience=20, batch_size=min(32, len(y)))
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self.model.predict_proba(X)[:, 1]
