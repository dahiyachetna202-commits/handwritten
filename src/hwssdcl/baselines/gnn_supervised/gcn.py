"""Graph convolutional network [Kipf & Welling, ICLR 2017] on the HSTG."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .._base import BaseDetector

__all__ = ["GCNDetector"]


class _GCN(nn.Module):
    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        dims = [in_dim] + [hidden] * layers
        self.linears = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(layers)])
        self.dropout = dropout
        self.head = nn.Linear(hidden, 1)

    def forward(self, A_hat: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        H = X
        for lin in self.linears:
            H = F.relu(lin(A_hat @ H))
            H = F.dropout(H, p=self.dropout, training=self.training)
        return self.head(H).squeeze(-1)


class GCNDetector(BaseDetector):
    """Graph-level forward pass; downstream code pools to writer level."""

    def __init__(self, hidden: int = 64, layers: int = 2, dropout: float = 0.1,
                 **kwargs) -> None:
        super().__init__(hidden=hidden, layers=layers, dropout=dropout, **kwargs)
        self.hidden = hidden
        self.layers = layers
        self.dropout = dropout
        self.model: _GCN | None = None
        self._A_hat_train: torch.Tensor | None = None

    def fit_graph(self, A_hat: torch.Tensor, X: torch.Tensor, y: torch.Tensor,
                   epochs: int = 300, lr: float = 1e-3, wd: float = 1e-5) -> "GCNDetector":
        torch.manual_seed(0)
        self.model = _GCN(X.shape[-1], self.hidden, self.layers, self.dropout)
        optim = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            self.model.train(); optim.zero_grad()
            logits = self.model(A_hat, X)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward(); optim.step()
        self._A_hat_train = A_hat
        self.fitted_ = True
        return self

    def predict_proba_graph(self, A_hat: torch.Tensor, X: torch.Tensor) -> np.ndarray:
        self._check_fitted()
        self.model.eval()
        with torch.no_grad():
            return torch.sigmoid(self.model(A_hat, X)).numpy()

    # ---- flat interface used by nested_cv (for tabular fallback) ----
    def fit(self, X: np.ndarray, y: np.ndarray) -> "GCNDetector":
        raise NotImplementedError(
            "GCNDetector operates on a graph; use fit_graph / predict_proba_graph.")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError
