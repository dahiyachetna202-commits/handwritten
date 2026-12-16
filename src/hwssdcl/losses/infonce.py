"""Standard InfoNCE for ablation A2."""
from __future__ import annotations

import torch

__all__ = ["infonce_loss"]


def infonce_loss(
    anchors: torch.Tensor,
    positives: torch.Tensor,
    negatives: list[torch.Tensor],
    temperature: float = 0.5,
) -> torch.Tensor:
    """-log( exp(sim+) / (exp(sim+) + sum exp(sim-)) ) averaged over anchors."""
    tau = float(temperature)
    total = anchors.new_zeros(())
    count = 0
    for n, u_n in enumerate(anchors):
        p_n = positives[n]
        B_n = negatives[n]
        if B_n.numel() == 0:
            continue
        sim_pos = (u_n @ p_n) / tau
        sim_neg = (B_n @ u_n) / tau
        denom = torch.logsumexp(torch.cat([sim_pos.unsqueeze(0), sim_neg]), dim=0)
        total = total - (sim_pos - denom)
        count += 1
    if count == 0:
        return anchors.new_zeros((), requires_grad=True)
    return total / count
