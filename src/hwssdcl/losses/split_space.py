"""The split-space objective (Eqs. 3 and 4 of the paper).

- Attraction is a mean squared distance between two projected (propagated)
  views over the set S of nodes retained in BOTH views.
- Repulsion is a decoupled log-sum-exp in the graph-free ego space.

Because no term shares a normaliser with another, tau_r, lambda and the
attraction scale are tuned independently.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .decoupled import decoupled_log_sum_exp

__all__ = ["SplitSpaceLoss", "split_space_loss"]


@dataclass
class SplitSpaceLossOutput:
    total: torch.Tensor
    attraction: torch.Tensor
    repulsion: torch.Tensor


class SplitSpaceLoss(nn.Module):
    def __init__(self, tau_r: float = 0.5, lam: float = 1.0) -> None:
        super().__init__()
        self.tau_r = float(tau_r)
        self.lam = float(lam)

    def forward(
        self,
        p_view1: torch.Tensor,     # (|S|, D) projected positives, view 1
        p_view2: torch.Tensor,     # (|S|, D) projected positives, view 2
        u_anchors: torch.Tensor,   # (|V|, D) ego embeddings of anchors
        negative_sets: list[torch.Tensor],  # per-anchor negative sets in ego space
    ) -> SplitSpaceLossOutput:
        if p_view1.shape != p_view2.shape:
            raise ValueError("Both views must have the same shape in S.")
        attr = ((p_view1 - p_view2) ** 2).sum(dim=-1).mean()
        rep  = decoupled_log_sum_exp(u_anchors, negative_sets, self.tau_r)
        total = attr + self.lam * rep
        return SplitSpaceLossOutput(total=total, attraction=attr, repulsion=rep)


def split_space_loss(
    p_view1: torch.Tensor,
    p_view2: torch.Tensor,
    u_anchors: torch.Tensor,
    negative_sets: list[torch.Tensor],
    tau_r: float = 0.5,
    lam: float = 1.0,
) -> SplitSpaceLossOutput:
    return SplitSpaceLoss(tau_r=tau_r, lam=lam)(
        p_view1, p_view2, u_anchors, negative_sets
    )
