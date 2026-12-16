"""One-dimensional CNN over the flat 450-dim writer vector.

The vector is reshaped to (18 characteristics, 25 tasks) for DARWIN and
analogous layouts for other cohorts, so that convolutions see the
characteristic dimension and pool across tasks.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .._base import BaseDetector

__all__ = ["CNN1DDetector"]


class _CNN1D(nn.Module):
    def __init__(self, n_characteristics: int, n_tasks: int, channels: int = 64,
                 kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_c = n_characteristics
        self.n_t = n_tasks
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(n_characteristics, channels, kernel_size, padding=pad),
            nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad),
            nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, n_c * n_t) -> (B, n_c, n_t)
        x = x.view(x.shape[0], self.n_c, self.n_t)
        return self.net(x).squeeze(-1)


class CNN1DDetector(BaseDetector):
    def __init__(self, n_characteristics: int = 18, n_tasks: int = 25,
                 channels: int = 64, kernel_size: int = 3, dropout: float = 0.1,
                 epochs: int = 200, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-5, **kwargs) -> None:
        super().__init__(channels=channels, kernel_size=kernel_size, dropout=dropout,
                         epochs=epochs, learning_rate=learning_rate,
                         weight_decay=weight_decay, **kwargs)
        self.epochs = epochs
        self.lr = learning_rate
        self.wd = weight_decay
        self.n_c = n_characteristics
        self.n_t = n_tasks
        self.model: _CNN1D | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CNN1DDetector":
        # Recompute number of tasks from the vector width if not supplied.
        n_total = X.shape[1]
        n_t = n_total // self.n_c
        torch.manual_seed(0)
        self.model = _CNN1D(self.n_c, n_t,
                            self.params["channels"], self.params["kernel_size"],
                            self.params["dropout"])
        xt = torch.as_tensor(X, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.float32)
        optim = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        pos_weight = torch.tensor([(y == 0).sum() / max((y == 1).sum(), 1)])
        for _ in range(self.epochs):
            self.model.train(); optim.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self.model(xt), yt, pos_weight=pos_weight)
            loss.backward(); optim.step()
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        self.model.eval()
        with torch.no_grad():
            return torch.sigmoid(self.model(torch.as_tensor(X, dtype=torch.float32))).numpy()
