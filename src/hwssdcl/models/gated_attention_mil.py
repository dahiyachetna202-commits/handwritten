"""Gated attention-based multiple-instance pooling (Eqs. 5-6).

Summarises a writer's bag of task embeddings into a single vector.
A missing task is simply absent from the softmax, so no imputation is
needed (Section 4.4 of the paper).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["GatedAttentionMIL"]


class GatedAttentionMIL(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.V = nn.Linear(input_dim, hidden_dim)
        self.U = nn.Linear(input_dim, hidden_dim)
        self.w = nn.Linear(hidden_dim, 1)

    def forward(self, H: torch.Tensor, mask: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (z, attention_weights) for a single writer's bag.

        ``H`` has shape (T_i, D). If ``mask`` is given (shape (T_i,), bool),
        missing tasks are excluded from both softmax and the sum.
        """
        a_hidden = torch.tanh(self.V(H)) * torch.sigmoid(self.U(H))
        logits = self.w(a_hidden).squeeze(-1)                 # (T_i,)
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        a = F.softmax(logits, dim=0)
        z = (a.unsqueeze(-1) * H).sum(dim=0)
        return z, a
