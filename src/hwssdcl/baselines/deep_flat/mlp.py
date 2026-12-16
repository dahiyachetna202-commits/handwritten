"""Flat multilayer perceptron on the 450-dim writer vector."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .._base import BaseDetector

__all__ = ["MLPFlatDetector"]


class _MLP(nn.Module):
    def __init__(self, in_dim: int, width: int = 128, depth: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.GELU(), nn.Dropout(dropout)]
            d = width
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class MLPFlatDetector(BaseDetector):
    def __init__(self, width: int = 128, depth: int = 2, dropout: float = 0.1,
                 epochs: int = 200, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-5, **kwargs) -> None:
        super().__init__(width=width, depth=depth, dropout=dropout,
                         epochs=epochs, learning_rate=learning_rate,
                         weight_decay=weight_decay, **kwargs)
        self.epochs = epochs
        self.lr = learning_rate
        self.wd = weight_decay
        self.model: _MLP | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPFlatDetector":
        torch.manual_seed(0)
        self.model = _MLP(X.shape[1], self.params["width"], self.params["depth"],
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
