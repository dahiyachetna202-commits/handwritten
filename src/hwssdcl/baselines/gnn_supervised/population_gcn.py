"""Population-graph GCN [Parisot et al., Medical Image Analysis, 2018].

The population graph places writers as nodes with phenotypic-similarity
edges (here derived from the same characteristic distances as the HSTG).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .._base import BaseDetector

__all__ = ["PopulationGCN"]


class _PopGCN(nn.Module):
    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        d = in_dim
        for _ in range(layers):
            self.layers.append(nn.Linear(d, hidden))
            d = hidden
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, A_hat: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        H = X
        for lin in self.layers:
            H = F.relu(lin(A_hat @ H))
            H = F.dropout(H, p=self.dropout, training=self.training)
        return self.head(H).squeeze(-1)


class PopulationGCN(BaseDetector):
    def __init__(self, hidden: int = 64, layers: int = 2, dropout: float = 0.1,
                 **kwargs) -> None:
        super().__init__(hidden=hidden, layers=layers, dropout=dropout, **kwargs)
        self.hidden = hidden; self.layers = layers; self.dropout = dropout
        self.model: _PopGCN | None = None

    def fit_graph(self, A_hat: torch.Tensor, X: torch.Tensor, y: torch.Tensor,
                  epochs: int = 300, lr: float = 1e-3, wd: float = 1e-5) -> "PopulationGCN":
        torch.manual_seed(0)
        self.model = _PopGCN(X.shape[-1], self.hidden, self.layers, self.dropout)
        optim = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            self.model.train(); optim.zero_grad()
            logits = self.model(A_hat, X)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward(); optim.step()
        self.fitted_ = True
        return self

    def fit(self, X, y): raise NotImplementedError
    def predict_proba(self, X): raise NotImplementedError
