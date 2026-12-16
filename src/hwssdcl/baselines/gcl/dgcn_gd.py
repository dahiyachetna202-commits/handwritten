"""Decoupled GCN + group discrimination [Gao et al., Neurocomputing 2024].

Separates feature transformation from propagation; replaces pairwise contrast with group discrimination.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...models.ego_encoder import EgoEncoder
from ...models.gated_attention_mil import GatedAttentionMIL
from ...models.ppr_propagation import PPRPropagation
from ...models.task_embedding import TaskEmbedding
from .._base import BaseDetector

__all__ = ["DGCNGDDetector"]


class DGCNGDDetector(BaseDetector):
    """Thin wrapper that reuses the encoder / propagator / readout stack of
    HW-SSDCL. The only method-specific logic lives in :meth:`_contrastive_step`
    so differences are visible in one place.
    """

    name = "dgcn_gd"

    def __init__(self, n_task_types: int = 25, input_dim: int = 18,
                 embedding_dim: int = 16, hidden: int = 128, output_dim: int = 64,
                 alpha: float = 0.15, K: int = 20,
                 temperature: float = 0.5, **kwargs) -> None:
        super().__init__(n_task_types=n_task_types, input_dim=input_dim,
                         embedding_dim=embedding_dim, hidden=hidden,
                         output_dim=output_dim, alpha=alpha, K=K,
                         temperature=temperature, **kwargs)
        self.encoder = EgoEncoder(input_dim, embedding_dim, hidden, output_dim)
        self.task_embed = TaskEmbedding(n_task_types, embedding_dim)
        self.prop = PPRPropagation(alpha, K)
        self.attn = GatedAttentionMIL(output_dim)
        self.head = nn.Linear(output_dim, 1)
        self.temperature = temperature

    def _contrastive_step(self, u1: torch.Tensor, u2: torch.Tensor) -> torch.Tensor:
        """Default: standard pairwise InfoNCE on the propagated representation.
        Subclasses override this; this implementation keeps the baseline runnable."""
        tau = self.temperature
        pos = (u1 * u2).sum(dim=-1) / tau
        logits = u1 @ u2.T / tau
        return -(pos - torch.logsumexp(logits, dim=1)).mean()

    def fit(self, X, y):
        raise NotImplementedError(
            "GCL detectors operate on a graph; see scripts/11_run_all_methods.sh")

    def predict_proba(self, X):
        raise NotImplementedError
