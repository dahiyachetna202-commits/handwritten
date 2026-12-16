"""APPNP [Gasteiger, Bojchevski & Gunnemann, ICLR 2019].

Predict then propagate with a personalized PageRank propagator.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...models.ppr_propagation import PPRPropagation
from .._base import BaseDetector

__all__ = ["APPNPDetector"]


class _APPNP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, alpha: float, K: int,
                 dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.prop = PPRPropagation(alpha=alpha, K=K)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, A_hat: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        h = F.dropout(F.gelu(self.fc1(X)), p=self.dropout, training=self.training)
        h = self.fc2(h)
        h = self.prop(A_hat, h)
        return self.head(h).squeeze(-1)


class APPNPDetector(BaseDetector):
    def __init__(self, hidden: int = 64, alpha: float = 0.15, K: int = 20,
                 dropout: float = 0.1, **kwargs) -> None:
        super().__init__(hidden=hidden, alpha=alpha, K=K, dropout=dropout, **kwargs)
        self.hidden = hidden; self.alpha = alpha
        self.K = K; self.dropout = dropout
        self.model: _APPNP | None = None

    def fit_graph(self, A_hat: torch.Tensor, X: torch.Tensor, y: torch.Tensor,
                  epochs: int = 300, lr: float = 1e-3, wd: float = 1e-5) -> "APPNPDetector":
        torch.manual_seed(0)
        self.model = _APPNP(X.shape[-1], self.hidden, self.alpha, self.K, self.dropout)
        optim = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            self.model.train(); optim.zero_grad()
            logits = self.model(A_hat, X)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward(); optim.step()
        self.fitted_ = True
        return self

    def fit(self, X, y): raise NotImplementedError("APPNPDetector operates on a graph.")
    def predict_proba(self, X): raise NotImplementedError
