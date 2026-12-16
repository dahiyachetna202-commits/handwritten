"""Decoupled log-sum-exp (DCL): removes the positive from the denominator.

This is what Proposition 1 uses to argue that the two loss terms can be
read from different representations - the attraction gradient no longer
carries the coupling factor comparing positive against negatives.
"""
from __future__ import annotations

import torch

__all__ = ["decoupled_log_sum_exp"]


def decoupled_log_sum_exp(
    anchors: torch.Tensor,      # (N, D) unit-norm
    negatives: list[torch.Tensor],   # per-anchor negative sets, each (B_n, D)
    temperature: float = 0.5,
) -> torch.Tensor:
    """Mean over anchors of log sum_m exp(u_n^T u_m / tau_r).

    The positive view does not enter the denominator (Eq. 4 of the paper).
    """
    if anchors.ndim != 2:
        raise ValueError(f"anchors must be (N, D); got {tuple(anchors.shape)}")
    tau = float(temperature)
    total = anchors.new_zeros(())
    count = 0
    for n, u_n in enumerate(anchors):
        B_n = negatives[n]
        if B_n.numel() == 0:
            continue
        logits = (B_n @ u_n) / tau
        total = total + torch.logsumexp(logits, dim=0)
        count += 1
    if count == 0:
        return anchors.new_zeros((), requires_grad=True)
    return total / count
