"""Truncated personalized-PageRank propagation (Eq. 2).

Carries no trainable parameters. One forward call runs K power-iteration
steps of the augmented symmetric-normalised adjacency with teleport
probability alpha. The repulsion gradient never traverses this module, so
it is wrapped as a plain ``nn.Module`` for state_dict uniformity.
"""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["PPRPropagation"]


class PPRPropagation(nn.Module):
    def __init__(self, alpha: float = 0.15, K: int = 20) -> None:
        super().__init__()
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie in (0,1); got {alpha}")
        if K < 1:
            raise ValueError(f"K must be >= 1; got {K}")
        self.alpha = float(alpha)
        self.K = int(K)

    def forward(self, A_hat: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        """Pi_K @ U, where Pi_K is the truncated PPR operator.

        ``A_hat`` is the symmetric-normalised adjacency (dense or sparse).
        ``U`` is the (N, D) ego representation.
        """
        H = U
        for _ in range(self.K):
            H = (1.0 - self.alpha) * (A_hat @ H) + self.alpha * U
        return H
