"""Learnable embedding of a task's type (Section 4.2)."""
from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["TaskEmbedding"]


class TaskEmbedding(nn.Module):
    def __init__(self, n_task_types: int, embedding_dim: int = 16) -> None:
        super().__init__()
        self.embedding = nn.Embedding(n_task_types, embedding_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
        self.embedding_dim = embedding_dim

    def forward(self, task_idx: torch.Tensor) -> torch.Tensor:
        return self.embedding(task_idx)
