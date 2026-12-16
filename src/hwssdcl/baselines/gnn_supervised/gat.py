"""Graph attention network [Velickovic et al., ICLR 2018]."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from .._base import BaseDetector

__all__ = ["GATDetector"]


class _GAT(nn.Module):
    def __init__(self, in_dim: int, hidden: int, layers: int, heads: int,
                 dropout: float) -> None:
        super().__init__()
        self.convs = nn.ModuleList()
        d = in_dim
        for i in range(layers):
            out = hidden if i < layers - 1 else hidden
            h = heads if i < layers - 1 else 1
            self.convs.append(GATConv(d, out, heads=h, dropout=dropout))
            d = out * h
        self.head = nn.Linear(d, 1)

    def forward(self, edge_index: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = F.elu(conv(x, edge_index))
        return self.head(x).squeeze(-1)


class GATDetector(BaseDetector):
    def __init__(self, hidden: int = 64, layers: int = 2, heads: int = 4,
                 dropout: float = 0.1, **kwargs) -> None:
        super().__init__(hidden=hidden, layers=layers, heads=heads, dropout=dropout, **kwargs)
        self.hidden = hidden; self.layers = layers
        self.heads = heads;   self.dropout = dropout
        self.model: _GAT | None = None

    def fit_graph(self, edge_index: torch.Tensor, X: torch.Tensor, y: torch.Tensor,
                  epochs: int = 300, lr: float = 1e-3, wd: float = 1e-5) -> "GATDetector":
        torch.manual_seed(0)
        self.model = _GAT(X.shape[-1], self.hidden, self.layers, self.heads, self.dropout)
        optim = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            self.model.train(); optim.zero_grad()
            logits = self.model(edge_index, X)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward(); optim.step()
        self.fitted_ = True
        return self

    def fit(self, X, y):
        raise NotImplementedError("GATDetector operates on a graph.")

    def predict_proba(self, X):
        raise NotImplementedError
