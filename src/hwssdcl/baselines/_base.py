"""Common base class shared by every baseline detector.

Every baseline implements ``fit(X_train, y_train)`` and
``predict_proba(X_test) -> np.ndarray``. The nested-CV runner calls these
through the registry and treats everything else as opaque.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

__all__ = ["BaseDetector"]


class BaseDetector(ABC):
    """Interface that every detector in :mod:`hwssdcl.baselines` fulfils."""

    def __init__(self, **kwargs) -> None:
        self.params = dict(kwargs)
        self.fitted_: bool = False

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseDetector":
        ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return the predicted probability of the positive class."""

    def _check_fitted(self) -> None:
        if not self.fitted_:
            raise RuntimeError(f"{self.__class__.__name__} used before .fit().")
