"""Projection head g_phi used in Stage 1 only (Section 4.2)."""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["ProjectionHead"]


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        p = self.net(h)
        return torch.nn.functional.normalize(p, dim=-1)
