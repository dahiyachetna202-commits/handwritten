"""Graph-free ego encoder f_theta (Section 4.2).

A single multilayer perceptron, shared by every task and cohort, maps a
node's own characteristics concatenated with a learnable task embedding to
``d`` dimensions, unit-normalised. The repulsion term reads its gradient
from this representation: by Proposition 2, no aggregation path exists.
"""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["EgoEncoder"]


class EgoEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 18,
        task_embedding_dim: int = 16,
        hidden_dim: int = 128,
        output_dim: int = 64,
        depth: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim + task_embedding_dim
        for i in range(depth - 1):
            layers += [nn.Linear(in_dim, hidden_dim), nn.GELU()]
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor, task_emb: torch.Tensor) -> torch.Tensor:
        z = torch.cat([x, task_emb], dim=-1)
        u = self.net(z)
        return torch.nn.functional.normalize(u, dim=-1)
