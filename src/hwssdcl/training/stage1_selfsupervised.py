"""Stage 1: self-supervised pretraining with the split-space objective.

Only the ego encoder, the task embedding and the projection head are updated.
The propagator carries no trainable parameters; the repulsion gradient
never enters it (Proposition 2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from ..losses.split_space import SplitSpaceLoss
from ..models.hw_ssdcl import HWSSDCLDetector
from ..utils.logging import get_logger

__all__ = ["run_stage1", "Stage1Config", "Stage1Result"]


@dataclass
class Stage1Config:
    max_epochs: int = 500
    plateau_patience: int = 50
    plateau_delta: float = 1.0e-4
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-5
    tau_r: float = 0.5
    lam: float = 1.0


@dataclass
class Stage1Result:
    final_loss: float
    stopped_epoch: int
    history: list[float]


def run_stage1(
    model: HWSSDCLDetector,
    view_builder: Callable[[int], tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                        torch.Tensor, torch.Tensor,
                                        list[torch.Tensor]]],
    cfg: Stage1Config,
) -> Stage1Result:
    """Run the Stage 1 loop.

    ``view_builder(epoch)`` returns a tuple::

        x1, task_idx1, A_hat1, x2, task_idx2, A_hat2, retained_mask,
        negative_sets_in_ego

    - x1/x2         : (N, 18) characteristics per view
    - task_idx1/2   : (N,) task-type indices
    - A_hat1/2      : (N, N) propagation matrices
    - retained_mask : (N,) bool, True for nodes kept in BOTH views
    - negative_sets : per-anchor list of ego embeddings from other writers
    """
    logger = get_logger("stage1")
    criterion = SplitSpaceLoss(tau_r=cfg.tau_r, lam=cfg.lam)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    history: list[float] = []
    best = float("inf")
    since_improved = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        (x1, t1, A1, x2, t2, A2, retained, negs) = view_builder(epoch)
        out1 = model.forward_stage1(x1, t1, A1)
        out2 = model.forward_stage1(x2, t2, A2)
        p1 = out1.p[retained]
        p2 = out2.p[retained]
        u = torch.cat([out1.u, out2.u], dim=0)
        # ``negs`` is already a list of per-anchor negative tensors in ego space.
        loss_out = criterion(p1, p2, u, negs)
        optim.zero_grad()
        loss_out.total.backward()
        optim.step()
        v = float(loss_out.total.item())
        history.append(v)
        if v + cfg.plateau_delta < best:
            best = v
            since_improved = 0
        else:
            since_improved += 1
        if epoch % 25 == 0:
            logger.info("Stage1 epoch %d loss=%.4f (attr=%.4f rep=%.4f)",
                        epoch, v, float(loss_out.attraction.item()),
                        float(loss_out.repulsion.item()))
        if since_improved >= cfg.plateau_patience:
            logger.info("Stage1 stopped at epoch %d (plateau).", epoch)
            return Stage1Result(final_loss=v, stopped_epoch=epoch, history=history)
    return Stage1Result(final_loss=history[-1], stopped_epoch=cfg.max_epochs, history=history)
