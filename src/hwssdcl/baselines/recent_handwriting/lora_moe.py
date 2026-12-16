"""Low-rank mixture of experts [Wang et al., arXiv:2605.04079, 2026].

Implements the low-rank adaptation of a small MoE over the flat writer
vector. A soft gate assigns each sample to ``n_experts`` low-rank experts
and the outputs are mixed by the gate probabilities.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .._base import BaseDetector

__all__ = ["LoRAMoEWang2026"]


class _LoRAExpert(nn.Module):
    def __init__(self, in_dim: int, rank: int, hidden: int) -> None:
        super().__init__()
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up   = nn.Linear(rank, hidden)
        self.cls  = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cls(F.gelu(self.up(self.down(x)))).squeeze(-1)


class _MoE(nn.Module):
    def __init__(self, in_dim: int, n_experts: int, rank: int, hidden: int) -> None:
        super().__init__()
        self.experts = nn.ModuleList([_LoRAExpert(in_dim, rank, hidden) for _ in range(n_experts)])
        self.gate = nn.Linear(in_dim, n_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.stack([e(x) for e in self.experts], dim=-1)   # (B, E)
        w = F.softmax(self.gate(x), dim=-1)
        return (w * logits).sum(dim=-1)


class LoRAMoEWang2026(BaseDetector):
    def __init__(self, n_experts: int = 4, rank: int = 8, hidden: int = 128,
                 epochs: int = 200, learning_rate: float = 1e-3,
                 weight_decay: float = 1e-5, **kwargs) -> None:
        super().__init__(n_experts=n_experts, rank=rank, hidden=hidden,
                         epochs=epochs, learning_rate=learning_rate,
                         weight_decay=weight_decay, **kwargs)
        self.epochs = epochs
        self.lr = learning_rate
        self.wd = weight_decay
        self.model: _MoE | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LoRAMoEWang2026":
        torch.manual_seed(0)
        in_dim = X.shape[1]
        self.model = _MoE(in_dim, self.params["n_experts"], self.params["rank"], self.params["hidden"])
        xt = torch.as_tensor(X, dtype=torch.float32)
        yt = torch.as_tensor(y, dtype=torch.float32)
        pos_weight = torch.tensor([(y == 0).sum() / max((y == 1).sum(), 1)])
        optim = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        for _ in range(self.epochs):
            self.model.train()
            optim.zero_grad()
            logits = self.model(xt)
            loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_weight)
            loss.backward(); optim.step()
        self.fitted_ = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.as_tensor(X, dtype=torch.float32))
            return torch.sigmoid(logits).numpy()
