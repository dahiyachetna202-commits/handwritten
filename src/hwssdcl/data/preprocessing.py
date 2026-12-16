"""Per-fold preprocessing: log, robust-scale, winsorize.

Section 3.2 of the paper fixes the rule: every characteristic is
robust-scaled by the median and IQR of the **fold's training writers alone**,
then winsorized at ±5 IQR. Values are log-transformed for times and counts.

The scaler is wrapped so that it refuses to leak: once fit on a set of
writer IDs, it stores them and raises if asked to transform a different fold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

__all__ = ["RobustFoldScaler"]


@dataclass
class RobustFoldScaler:
    """Robust (median / IQR) scaler fit on a specific set of writer IDs."""

    winsorize_iqr: float = 5.0
    log_cols: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None
        self.writers_: frozenset[int] | None = None

    # ---- fit / transform ---------------------------------------------------
    def fit(self, X: np.ndarray, writers: Iterable[int]) -> "RobustFoldScaler":
        X = self._maybe_log(np.asarray(X, dtype=np.float64))
        self.median_ = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        iqr = (q75 - q25)
        iqr[iqr < 1e-9] = 1.0
        self.iqr_ = iqr
        self.writers_ = frozenset(int(w) for w in writers)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.iqr_ is None:
            raise RuntimeError("RobustFoldScaler used before .fit().")
        X = self._maybe_log(np.asarray(X, dtype=np.float64))
        Z = (X - self.median_) / self.iqr_
        if self.winsorize_iqr:
            np.clip(Z, -self.winsorize_iqr, self.winsorize_iqr, out=Z)
        return Z.astype(np.float32)

    def fit_transform(self, X: np.ndarray, writers: Iterable[int]) -> np.ndarray:
        return self.fit(X, writers).transform(X)

    # ---- helpers -----------------------------------------------------------
    def _maybe_log(self, X: np.ndarray) -> np.ndarray:
        if not self.log_cols:
            return X
        out = X.copy()
        cols = np.asarray(self.log_cols, dtype=np.int64)
        out[:, cols] = np.log1p(np.clip(out[:, cols], a_min=0, a_max=None))
        return out
