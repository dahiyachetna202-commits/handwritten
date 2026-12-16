"""Top-level HW-SSDCL model (Section 4 of the paper).

Combines the ego encoder, task embedding, PPR propagation, projection head
(Stage 1 only) and the gated attention-MIL detection head. The two
representation paths - ego (``u``) and propagated (``h``) - are both
returned, so the loss layer can read each term from the right space.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .ego_encoder import EgoEncoder
from .gated_attention_mil import GatedAttentionMIL
from .ppr_propagation import PPRPropagation
from .projection_head import ProjectionHead
from .task_embedding import TaskEmbedding

__all__ = ["HWSSDCLDetector", "HWSSDCLOutput"]


@dataclass
class HWSSDCLOutput:
    u: torch.Tensor                     # (N, D) ego embedding, unit-norm
    h: torch.Tensor                     # (N, D) propagated embedding
    p: torch.Tensor | None = None       # (N, D) projected (Stage 1 only)


class HWSSDCLDetector(nn.Module):
    def __init__(
        self,
        n_task_types: int,
        input_dim: int = 18,
        embedding_dim: int = 16,
        encoder_hidden: int = 128,
        encoder_depth: int = 2,
        output_dim: int = 64,
        projection_hidden: int = 128,
        projection_dim: int = 64,
        alpha: float = 0.15,
        K: int = 20,
        attention_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.task_embedding = TaskEmbedding(n_task_types, embedding_dim)
        self.encoder = EgoEncoder(
            input_dim=input_dim,
            task_embedding_dim=embedding_dim,
            hidden_dim=encoder_hidden,
            output_dim=output_dim,
            depth=encoder_depth,
        )
        self.propagator = PPRPropagation(alpha=alpha, K=K)
        self.projection = ProjectionHead(output_dim, projection_hidden, projection_dim)
        self.attention = GatedAttentionMIL(output_dim, attention_hidden)
        self.classifier = nn.Linear(output_dim, 1)
        self.output_dim = output_dim

    # ------------- representation paths --------------
    def encode(self, x: torch.Tensor, task_idx: torch.Tensor) -> torch.Tensor:
        """Ego embedding u. No graph enters this map."""
        task_emb = self.task_embedding(task_idx)
        return self.encoder(x, task_emb)

    def propagate(self, u: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
        """Propagated embedding h = Pi_K u."""
        return self.propagator(A_hat, u)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        """Projection head, used only during Stage 1."""
        return self.projection(h)

    # ------------- forward paths ---------------------
    def forward_stage1(
        self, x: torch.Tensor, task_idx: torch.Tensor, A_hat: torch.Tensor,
    ) -> HWSSDCLOutput:
        u = self.encode(x, task_idx)
        h = self.propagate(u, A_hat)
        p = self.project(h)
        return HWSSDCLOutput(u=u, h=h, p=p)

    def forward_stage2(
        self, x: torch.Tensor, task_idx: torch.Tensor, A_hat: torch.Tensor,
    ) -> HWSSDCLOutput:
        u = self.encode(x, task_idx)
        h = self.propagate(u, A_hat)
        return HWSSDCLOutput(u=u, h=h, p=None)

    def pool_and_classify(
        self,
        H: torch.Tensor,                      # (T_i, D) for one writer
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z, a = self.attention(H, mask=mask)
        logit = self.classifier(z).squeeze(-1)
        return logit, a
